// src/categorical_class.cpp
//
// Native categorical object class, schema, and relational/category operations.
#include "table_internal.hpp"

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/number.h>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/broadcast.hpp>
#include <numkit/value/error.hpp>

namespace numkit::table {

namespace {

struct CatSchema
{
    keel::Array<keel::String> categories;
    bool isOrdinal = false;
    bool isProtected = false;

    explicit CatSchema(keel::Allocator *alloc) noexcept
        : categories(alloc)
    {}

    keel::i32 findCategory(keel::StringRef name) const noexcept
    {
        for (keel::usize i = 0u; i < categories.size(); ++i) {
            if (categories[i] == name)
                return keel::as<keel::i32>(i);
        }
        return -1;
    }
};

struct CatElemPayload final : NativePayload
{
    keel::Arc<CatSchema> schema;
    keel::u32 code = 0u; // 0 = <undefined>, 1..M = 1-based category index

    keel::Arc<NativePayload> clone(keel::Allocator *alloc = nullptr) const override
    {
        keel::Allocator *a = alloc ? alloc : keel::default_allocator();
        auto c = keel::make_arc_in<CatElemPayload>(a);
        c->schema = schema;
        c->code = code;
        return c;
    }

    keel::StringRef concreteClassName() const noexcept override
    {
        return "categorical";
    }
};

const CatElemPayload *catElem(const Value &v, keel::usize i) noexcept
{
    const auto *st = v.objectStateAt(i);
    return (st && st->native) ? static_cast<const CatElemPayload *>(st->native.get()) : nullptr;
}

keel::String formatCatNumber(keel::f64 d, keel::Allocator *alloc)
{
    if (keel::is_nan(d))
        return keel::String(alloc);
    char buf[64];
    return keel::String::from(keel::format_f64_general_to(d, 6, buf), alloc);
}

Value makeCategoricalArray(const Dims &d,
                           keel::Arc<CatSchema> schema,
                           const keel::Array<keel::u32> &codes,
                           keel::Allocator *mr)
{
    keel::Allocator *alloc = detail::effAlloc(mr);
    const keel::usize n = d.numel();
    if (n == 1u) {
        auto st = keel::make_arc_in<ObjectState>(alloc, alloc);
        auto p = keel::make_arc_in<CatElemPayload>(alloc);
        p->schema = keel::move(schema);
        p->code = codes[0u];
        st->native = keel::move(p);
        return Value::object("categorical", keel::move(st), false, mr);
    }
    keel::Array<keel::Arc<ObjectState>> states(alloc);
    states.reserve(n);
    for (keel::usize i = 0u; i < n; ++i) {
        auto st = keel::make_arc_in<ObjectState>(alloc, alloc);
        auto p = keel::make_arc_in<CatElemPayload>(alloc);
        p->schema = schema;
        p->code = (i < codes.size()) ? codes[i] : 0u;
        st->native = keel::move(p);
        states.push_back(keel::move(st));
    }
    return Value::objectArray("categorical", d, keel::move(states), false, mr);
}

const CatSchema *firstCatSchema(const Value &c) noexcept
{
    if (!c.isObject() || c.objectClassNameRef() != "categorical" || c.objectCount() == 0u)
        return nullptr;
    const auto *el = catElem(c, 0u);
    return el ? el->schema.get() : nullptr;
}

const CatSchema *requireCategorical(const Value &c, const char *fn)
{
    if (!c.isObject() || c.objectClassNameRef() != "categorical") {
        throw Error(keel::format("{}: expected categorical array, got '{}'", fn, mtypeName(c.type())),
                    0, 0, fn, "", keel::format_small<96>("numkit:{}:invalidInput", fn));
    }
    return firstCatSchema(c);
}

struct CatRawElem
{
    bool missing = false;
    bool isNum = false;
    keel::f64 numVal = 0.0;
    keel::String text;
};

void extractCatInputs(const Value &a,
                      Dims &outDims,
                      keel::Array<CatRawElem> &items,
                      bool &allNumeric,
                      keel::Allocator *alloc)
{
    allNumeric = (a.isNumeric() || a.isLogical());
    if (a.isObject() && a.objectClassNameRef() == "categorical") {
        outDims = a.dims();
        items.reserve(a.numel());
        for (keel::usize i = 0u; i < a.numel(); ++i) {
            const auto *el = catElem(a, i);
            CatRawElem raw{{}, false, 0.0, keel::String(alloc)};
            if (!el || !el->schema || el->code == 0u || el->code > el->schema->categories.size()) {
                raw.missing = true;
            } else {
                raw.text = el->schema->categories[el->code - 1u].clone(alloc);
            }
            items.push_back(keel::move(raw));
        }
        return;
    }
    if (a.isChar()) {
        if (a.dims().rows() <= 1u) {
            outDims = Dims(1u, 1u);
            keel::String s(a.asStringRef(), alloc);
            CatRawElem raw{s.empty(), false, 0.0, keel::move(s)};
            items.push_back(keel::move(raw));
            return;
        }
        const keel::usize nr = a.dims().rows(), nc = a.dims().cols();
        outDims = Dims(nr, 1u);
        const char *cd = a.charData();
        items.reserve(nr);
        for (keel::usize r = 0u; r < nr; ++r) {
            keel::String s(alloc);
            for (keel::usize c = 0u; c < nc; ++c)
                s.push_back(cd[r + c * nr]);
            while (!s.empty() && s[s.size() - 1u] == ' ')
                s.pop_back();
            CatRawElem raw{s.empty(), false, 0.0, keel::move(s)};
            items.push_back(keel::move(raw));
        }
        return;
    }
    outDims = a.dims();
    const keel::usize n = a.numel();
    items.reserve(n);
    if (a.isString()) {
        for (keel::usize i = 0u; i < n; ++i) {
            const bool miss = a.stringIsMissing(i) || a.stringElemRef(i).empty();
            keel::String s = miss ? keel::String(alloc) : keel::String(a.stringElemRef(i), alloc);
            items.push_back(CatRawElem{miss, false, 0.0, keel::move(s)});
        }
        return;
    }
    if (a.isCell()) {
        for (keel::usize i = 0u; i < n; ++i) {
            const Value &el = a.cellAt(i);
            if (el.isEmpty()) {
                items.push_back(CatRawElem{true, false, 0.0, keel::String(alloc)});
            } else if (el.isText()) {
                keel::String s = el.toString(alloc);
                items.push_back(CatRawElem{s.empty(), false, 0.0, keel::move(s)});
            } else if (el.isNumeric() || el.isLogical()) {
                const keel::f64 d = el.toScalar();
                items.push_back(CatRawElem{keel::is_nan(d), true, d, formatCatNumber(d, alloc)});
            } else {
                throw Error("categorical: unsupported cell element type",
                            0, 0, "categorical", "", "numkit:categorical:invalidCellElement");
            }
        }
        return;
    }
    if (a.isLogical()) {
        const keel::u8 *ld = a.logicalData();
        for (keel::usize i = 0u; i < n; ++i) {
            const keel::f64 d = ld[i] ? 1.0 : 0.0;
            items.push_back(CatRawElem{false, true, d, keel::String::from(ld[i] ? "true" : "false", alloc)});
        }
        return;
    }
    if (a.isNumeric()) {
        keel::ArenaTemp scratch = keel::get_scratch(alloc);
        const auto dv = a.viewDouble(scratch);
        for (keel::usize i = 0u; i < n; ++i) {
            const keel::f64 d = dv[i];
            const bool miss = keel::is_nan(d);
            items.push_back(CatRawElem{miss, true, d, miss ? keel::String(alloc) : formatCatNumber(d, alloc)});
        }
        return;
    }
    throw Error(keel::format("categorical: unsupported input type '{}'", mtypeName(a.type())),
                0, 0, "categorical", "", "numkit:categorical:invalidInputType");
}

Dims effectiveCatCompareDims(const Value &v) noexcept
{
    if (v.isChar() && v.dims().rows() <= 1u)
        return Dims(1u, 1u);
    return v.dims();
}

Value evalCategoricalCompare(keel::i32 cmpMode, const Value &lhs, const Value &rhs, keel::Allocator *mr)
{
    const bool lhsCat = lhs.isObject() && lhs.objectClassNameRef() == "categorical";
    const bool rhsCat = rhs.isObject() && rhs.objectClassNameRef() == "categorical";
    const Value &catRef = lhsCat ? lhs : rhs;
    const CatSchema *baseSchema = firstCatSchema(catRef);
    const bool ordinalReq = (cmpMode >= 2);
    if (ordinalReq && (!baseSchema || !baseSchema->isOrdinal)) {
        throw Error("Ordinal categorical array required for relational comparisons",
                    0, 0, "categorical", "", "numkit:categorical:notOrdinal");
    }

    Dims dOut;
    const Dims dL = effectiveCatCompareDims(lhs);
    const Dims dR = effectiveCatCompareDims(rhs);
    if (!broadcastDimsND(dL, dR, dOut)) {
        throw Error("Matrix dimensions must agree for categorical comparison",
                    0, 0, "categorical", "", "numkit:categorical:dimMismatch");
    }
    if (dOut.numel() == 0u)
        return createForDims(dOut, ValueType::LOGICAL, mr);

    auto readCode = [&](const Value &operand, keel::usize idx, bool &isMiss) -> keel::u32 {
        if (operand.isObject() && operand.objectClassNameRef() == "categorical") {
            const auto *el = catElem(operand, idx);
            if (!el || !el->schema || el->code == 0u || el->code > el->schema->categories.size()) {
                isMiss = true;
                return 0u;
            }
            if (el->schema.get() == baseSchema || !baseSchema) {
                isMiss = false;
                return el->code;
            }
            const keel::i32 mapped = baseSchema->findCategory(el->schema->categories[el->code - 1u].as_ref());
            if (mapped < 0) {
                isMiss = true;
                return 0u;
            }
            isMiss = false;
            return keel::as<keel::u32>(mapped + 1);
        }
        keel::StringRef s;
        if (operand.isString()) {
            if (operand.stringIsMissing(idx)) {
                isMiss = true;
                return 0u;
            }
            s = operand.stringElemRef(idx);
        } else if (operand.isChar()) {
            s = operand.asStringRef();
        } else if (operand.isCell()) {
            const Value &cel = operand.cellAt(idx);
            if (!cel.isText()) {
                isMiss = true;
                return 0u;
            }
            s = cel.asStringRef();
        } else {
            throw Error("categorical: unsupported operand for comparison",
                        0, 0, "categorical", "", "numkit:categorical:invalidCompareType");
        }
        const keel::i32 found = baseSchema ? baseSchema->findCategory(s) : -1;
        if (found < 0) {
            if (ordinalReq && !s.empty()) {
                throw Error(keel::format("categorical: category '{}' does not exist in ordinal categorical array", s),
                            0, 0, "categorical", "", "numkit:categorical:invalidCategory");
            }
            isMiss = s.empty();
            return 0u; // non-matching non-ordinal text compares unequal
        }
        isMiss = false;
        return keel::as<keel::u32>(found + 1);
    };

    auto cmpCodes = [&](keel::u32 a, bool aMiss, bool aInSet, keel::u32 b, bool bMiss, bool bInSet) -> bool {
        if (aMiss || bMiss)
            return cmpMode == 1;
        if (!aInSet || !bInSet)
            return cmpMode == 1;
        switch (cmpMode) {
        case 0: return a == b;
        case 1: return a != b;
        case 2: return a < b;
        case 3: return a <= b;
        case 4: return a > b;
        case 5: return a >= b;
        default: return false;
        }
    };

    Value out = (dOut.numel() == 1u)
        ? Value::logicalScalar(false, mr)
        : createForDimsUninit(dOut, ValueType::LOGICAL, mr);
    forEachBroadcastND(dL, dR, dOut, [&](keel::usize outIdx, keel::usize ia, keel::usize ib) {
        bool missA = false, missB = false;
        const keel::u32 ca = readCode(lhs, ia, missA);
        const keel::u32 cb = readCode(rhs, ib, missB);
        const bool ok = cmpCodes(ca, missA, ca != 0u, cb, missB, cb != 0u);
        if (out.isScalar())
            out = Value::logicalScalar(ok, mr);
        else
            out.logicalDataMut()[outIdx] = ok ? 1u : 0u;
    });
    return out;
}

keel::String formatCategoricalDisplay(const Value &self)
{
    keel::String os;
    const keel::usize nr = self.dims().rows(), nc = self.dims().cols();
    if (nr * nc == 0u) {
        keel::format_into(os, "  {}\xC3\x97{} empty categorical array\n", nr, nc);
        return os;
    }
    for (keel::usize r = 0u; r < nr; ++r) {
        os.append("  ");
        for (keel::usize c = 0u; c < nc; ++c) {
            if (c > 0u) os.append("  ");
            const auto *el = catElem(self, c * nr + r);
            if (el && el->schema && el->code > 0u && el->code <= el->schema->categories.size())
                os.append(el->schema->categories[el->code - 1u].as_ref());
            else
                os.append("<undefined>");
        }
        os.push_back('\n');
    }
    return os;
}

} // namespace

Value iscategorical(const Value &x, keel::Allocator *mr)
{
    return Value::logicalScalar(x.isObject() && x.objectClassNameRef() == "categorical", mr);
}

Value isordinal(const Value &c, keel::Allocator *mr)
{
    const CatSchema *s = requireCategorical(c, "isordinal");
    return Value::logicalScalar(s && s->isOrdinal, mr);
}

Value categories(const Value &c, keel::Allocator *mr)
{
    const CatSchema *s = requireCategorical(c, "categories");
    if (!s || s->categories.empty())
        return Value::cell(0u, 1u, mr);
    const keel::usize m = s->categories.size();
    Value out = Value::cell(m, 1u, mr);
    for (keel::usize i = 0u; i < m; ++i)
        out.cellAt(i) = Value::fromString(s->categories[i], mr);
    return out;
}

Value isundefined(const Value &c, keel::Allocator *mr)
{
    requireCategorical(c, "isundefined");
    if (c.isScalar()) {
        const auto *el = catElem(c, 0u);
        return Value::logicalScalar(!el || el->code == 0u, mr);
    }
    Value out = createLike(c, ValueType::LOGICAL, mr);
    keel::u8 *dst = out.logicalDataMut();
    for (keel::usize i = 0u; i < c.numel(); ++i) {
        const auto *el = catElem(c, i);
        dst[i] = (!el || el->code == 0u) ? 1u : 0u;
    }
    return out;
}

Value countcats(const Value &c, const Value &dim, keel::Allocator *mr)
{
    const CatSchema *s = requireCategorical(c, "countcats");
    const keel::usize m = s ? s->categories.size() : 0u;
    const Dims &d = c.dims();
    keel::i32 targetDim = dim.isUnset() || dim.isEmpty()
        ? d.firstNonSingletonDim()
        : argcheck::dimArg(dim, "countcats");
    const keel::i32 outNd = keel::max(d.ndim(), targetDim);
    keel::usize outBuf[Dims::kMaxRank];
    for (keel::i32 k = 0; k < outNd; ++k)
        outBuf[k] = (k + 1 == targetDim) ? m : d.dim(k);
    const Dims outD(outBuf, outNd);
    if (outD.numel() == 0u)
        return Value::forDims(outD, ValueType::DOUBLE, mr);
    Value out = Value::forDims(outD, ValueType::DOUBLE, mr);
    keel::f64 *dst = out.doubleDataMut();
    keel::usize inStride = 1u, outStride = 1u;
    for (keel::i32 k = 0; k + 1 < targetDim; ++k) {
        inStride *= d.dim(k);
        outStride *= outD.dim(k);
    }
    const keel::usize dimLen = d.dim(targetDim - 1);
    const keel::usize n = c.numel();
    for (keel::usize i = 0u; i < n; ++i) {
        const auto *el = catElem(c, i);
        if (!el || el->code == 0u || el->code > m)
            continue;
        const keel::usize inner = i % inStride;
        const keel::usize outer = i / (inStride * dimLen);
        const keel::usize outIdx = outer * (outStride * m) + keel::as<keel::usize>(el->code - 1u) * outStride + inner;
        dst[outIdx] += 1.0;
    }
    return out;
}

Value categorical(const Value &a, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    bool isOrdinal = false, isProtected = false, protectedExplicit = false;
    keel::usize nPos = opts.size();
    while (nPos >= 2u && detail::isSingleText(opts[nPos - 2u])) {
        const keel::String k = opts[nPos - 2u].toString();
        if (k.equals_ignore_ascii_case("Ordinal")) {
            isOrdinal = opts[nPos - 1u].toScalar() != 0.0;
            nPos -= 2u;
        } else if (k.equals_ignore_ascii_case("Protected")) {
            isProtected = opts[nPos - 1u].toScalar() != 0.0;
            protectedExplicit = true;
            nPos -= 2u;
        } else {
            break;
        }
    }
    if (isOrdinal && !protectedExplicit)
        isProtected = true;
    if (nPos > 2u)
        argcheck::checkNargin(1u + nPos, 1u, 3u, "categorical");

    keel::Allocator *alloc = detail::effAlloc(mr);
    Dims outDims;
    keel::Array<CatRawElem> aElems(alloc);
    bool aNumeric = false;
    extractCatInputs(a, outDims, aElems, aNumeric, alloc);

    auto schema = keel::make_arc_in<CatSchema>(alloc, alloc);
    schema->isOrdinal = isOrdinal;
    schema->isProtected = isProtected;

    keel::Array<keel::u32> codes(alloc);
    codes.resize(aElems.size());

    if (nPos == 0u) {
        if (aNumeric) {
            keel::Array<keel::f64> uniqNums(alloc);
            for (const auto &el : aElems) {
                if (el.missing) continue;
                bool dup = false;
                for (keel::f64 v : uniqNums) {
                    if (v == el.numVal) { dup = true; break; }
                }
                if (!dup) uniqNums.push_back(el.numVal);
            }
            keel::sort(uniqNums.begin(), uniqNums.end());
            for (keel::f64 v : uniqNums)
                schema->categories.push_back(formatCatNumber(v, alloc));
            for (keel::usize i = 0u; i < aElems.size(); ++i) {
                if (aElems[i].missing) continue;
                for (keel::usize k = 0u; k < uniqNums.size(); ++k) {
                    if (uniqNums[k] == aElems[i].numVal) {
                        codes[i] = keel::as<keel::u32>(k + 1u);
                        break;
                    }
                }
            }
        } else {
            for (const auto &el : aElems) {
                if (!el.missing && schema->findCategory(el.text.as_ref()) < 0)
                    schema->categories.push_back(el.text.clone(alloc));
            }
            keel::sort(schema->categories.begin(), schema->categories.end());
            for (keel::usize i = 0u; i < aElems.size(); ++i) {
                if (aElems[i].missing) continue;
                const keel::i32 idx = schema->findCategory(aElems[i].text.as_ref());
                codes[i] = (idx >= 0) ? keel::as<keel::u32>(idx + 1) : 0u;
            }
        }
    } else {
        Dims vDims;
        keel::Array<CatRawElem> vElems(alloc);
        bool vNumeric = false;
        extractCatInputs(opts[0], vDims, vElems, vNumeric, alloc);
        const bool hasCatNames = (nPos >= 2u);
        keel::Array<keel::String> catNames(alloc);
        if (hasCatNames) {
            catNames = TablePayload::extractNames(opts[1], "categorical", "catnames", alloc);
            if (catNames.size() != vElems.size()) {
                throw Error("categorical: category names count must match valueset count",
                            0, 0, "categorical", "", "numkit:categorical:catNamesMismatch");
            }
            for (const auto &cn : catNames)
                schema->categories.push_back(cn.clone(alloc));
        } else {
            for (const auto &ve : vElems) {
                if (!ve.missing && schema->findCategory(ve.text.as_ref()) < 0)
                    schema->categories.push_back(ve.text.clone(alloc));
            }
        }
        const bool matchNum = aNumeric && vNumeric;
        for (keel::usize i = 0u; i < aElems.size(); ++i) {
            if (aElems[i].missing) continue;
            for (keel::usize k = 0u; k < vElems.size(); ++k) {
                if (vElems[k].missing) continue;
                const bool eq = matchNum ? (aElems[i].numVal == vElems[k].numVal)
                                         : (aElems[i].text == vElems[k].text);
                if (eq) {
                    if (hasCatNames) {
                        codes[i] = keel::as<keel::u32>(k + 1u);
                    } else {
                        const keel::i32 cidx = schema->findCategory(vElems[k].text.as_ref());
                        codes[i] = (cidx >= 0) ? keel::as<keel::u32>(cidx + 1) : 0u;
                    }
                    break;
                }
            }
        }
    }

    return makeCategoricalArray(outDims, keel::move(schema), codes, mr);
}

namespace detail {

void registerCategoricalClass(PluginContext &ctx)
{
    keel::Allocator *clsAlloc = ctx.allocator() ? ctx.allocator() : keel::default_allocator();
    BuiltinClass cls;
    cls.name = keel::String::from("categorical", clsAlloc);
    cls.isHandle = false;

    cls.construct = [](keel::ArrayRef<Value> args, CallContext &c) -> Value {
        keel::Allocator *mr = ctxAlloc(c.engine);
        if (args.empty())
            return categorical(Value::matrix(0u, 0u, ValueType::DOUBLE, mr), {}, mr);
        return categorical(args[0], args.slice(1u), mr);
    };

    cls.methods.put(keel::String::from("isordinal", clsAlloc),
        [](Value &self, keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value> out, CallContext &c) {
            out[0] = isordinal(self, ctxAlloc(c.engine));
        });
    cls.methods.put(keel::String::from("isundefined", clsAlloc),
        [](Value &self, keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value> out, CallContext &c) {
            out[0] = isundefined(self, ctxAlloc(c.engine));
        });
    cls.methods.put(keel::String::from("categories", clsAlloc),
        [](Value &self, keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value> out, CallContext &c) {
            out[0] = categories(self, ctxAlloc(c.engine));
        });
    cls.methods.put(keel::String::from("countcats", clsAlloc),
        [](Value &self, keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> out, CallContext &c) {
            out[0] = countcats(self, args.empty() ? Value() : args[0], ctxAlloc(c.engine));
        });
    cls.methods.put(keel::String::from("string", clsAlloc),
        [](Value &self, keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value> out, CallContext &c) {
            keel::Allocator *mr = ctxAlloc(c.engine);
            if (self.isScalar()) {
                const auto *el = catElem(self, 0u);
                if (!el || !el->schema || el->code == 0u || el->code > el->schema->categories.size())
                    out[0] = Value::stringMissing(mr);
                else
                    out[0] = Value::stringScalar(el->schema->categories[el->code - 1u], mr);
                return;
            }
            Value r = allocStringForDims(self.dims(), mr);
            for (keel::usize i = 0u; i < self.numel(); ++i) {
                const auto *el = catElem(self, i);
                if (!el || !el->schema || el->code == 0u || el->code > el->schema->categories.size())
                    r.stringSetMissing(i);
                else
                    r.stringElemSet(i, el->schema->categories[el->code - 1u]);
            }
            out[0] = keel::move(r);
        });
    cls.methods.put(keel::String::from("char", clsAlloc),
        [](Value &self, keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value> out, CallContext &c) {
            const auto *el = catElem(self, 0u);
            const keel::StringRef s = (el && el->schema && el->code > 0u && el->code <= el->schema->categories.size())
                ? el->schema->categories[el->code - 1u].as_ref()
                : keel::StringRef("<undefined>");
            out[0] = Value::fromString(s, ctxAlloc(c.engine));
        });

    auto addCmpOp = [&](const char *opName, keel::i32 mode) {
        cls.ops.put(keel::String::from(opName, clsAlloc),
            [mode](Value &, keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> out, CallContext &c) {
                out[0] = evalCategoricalCompare(mode, args[0], args[1], ctxAlloc(c.engine));
            });
    };
    addCmpOp("eq", 0);
    addCmpOp("ne", 1);
    addCmpOp("lt", 2);
    addCmpOp("le", 3);
    addCmpOp("gt", 4);
    addCmpOp("ge", 5);

    cls.dispText = &formatCategoricalDisplay;
    ctx.registerClass(keel::move(cls));
}

} // namespace detail
} // namespace numkit::table
