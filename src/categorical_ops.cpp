// src/categorical_ops.cpp
//
// Category schema queries and mutations for numkit::table::categorical.
#include "categorical_internal.hpp"

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/array.h>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/dims_args.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/datatypes.hpp>
#include <numkit/value/object.hpp>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/string_ops.hpp>

namespace numkit::table {

namespace {

keel::Arc<detail::CatSchema> makeEmptySchema(keel::Allocator *alloc)
{
    return keel::make_arc_in<detail::CatSchema>(alloc, alloc);
}

Value rebuildCategorical(const Value &src,
                         keel::Arc<detail::CatSchema> schema,
                         keel::ArrayRef<keel::u32> remappedCodes,
                         keel::Allocator *mr)
{
    keel::Allocator *alloc = detail::effAlloc(mr);
    const keel::usize n = src.numel();
    keel::Array<keel::u32> codes(alloc);
    codes.resize(n);
    for (keel::usize i = 0u; i < n; ++i)
        codes[i] = (i < remappedCodes.size()) ? remappedCodes[i] : 0u;
    return detail::makeCategoricalArray(src.dims(), keel::move(schema), codes, mr);
}

keel::Array<keel::u32> readCodes(const Value &c, keel::Allocator *alloc)
{
    const keel::usize n = c.numel();
    keel::Array<keel::u32> codes(alloc);
    codes.resize(n);
    for (keel::usize i = 0u; i < n; ++i) {
        const auto *el = detail::catElem(c, i);
        codes[i] = el ? el->code : 0u;
    }
    return codes;
}

keel::String allocSingleTextName(const Value &v, keel::StringRef fn, keel::Allocator *alloc)
{
    auto names = TablePayload::extractNames(v, fn, "catname", alloc);
    if (names.size() != 1u || names[0].empty())
        throw Error(keel::format("{}: expected a single non-empty category name", fn),
                    0, 0, fn, "", keel::format("numkit:{}:invalidName", fn));
    return keel::move(names[0]);
}

} // namespace

Value isprotected(const Value &c, keel::Allocator *mr)
{
    const detail::CatSchema *s = detail::requireCategorical(c, "isprotected");
    return Value::logicalScalar(s && s->isProtected, mr);
}

Value categories(const Value &c, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    const detail::CatSchema *s = detail::requireCategorical(c, "categories");
    keel::String outType = keel::String::from("cell", detail::effAlloc(mr));
    if (!opts.empty()) {
        argcheck::ArgParser(opts, "categories", 2u)
            .unknownTag("unknownOption")
            .parse(argcheck::optString(outType, "OutputType"));
    }
    const bool asString = outType.equals_ignore_ascii_case("string");
    if (!asString && !outType.equals_ignore_ascii_case("cell"))
        throw Error("categories: OutputType must be 'cell' or 'string'",
                    0, 0, "categories", "", "numkit:categories:badOutputType");
    if (!s || s->categories.empty())
        return asString ? strings::array(0u, 0u, mr) : cells::create(0u, 0u, mr);
    const keel::usize m = s->categories.size();
    if (asString) {
        Value out = strings::array(m, 1u, mr);
        for (keel::usize i = 0u; i < m; ++i)
            strings::elemSet(out, i, s->categories[i]);
        return out;
    }
    Value out = cells::create(m, 1u, mr);
    for (keel::usize i = 0u; i < m; ++i)
        cells::atMut(out, i) = Value::fromString(s->categories[i], mr);
    return out;
}

Value categories(const Value &c, keel::Allocator *mr)
{
    return categories(c, {}, mr);
}

Value iscategory(const Value &c, const Value &catnames, keel::Allocator *mr)
{
    const detail::CatSchema *s = detail::requireCategorical(c, "iscategory");
    auto hasName = [s](keel::StringRef nm) -> bool {
        return s && !nm.empty() && s->findCategory(nm) >= 0;
    };
    if (catnames.isString()) {
        if (catnames.numel() == 1u) {
            const bool hit = !strings::isMissing(catnames, 0u) && hasName(strings::elemRef(catnames, 0u));
            return Value::logicalScalar(hit, mr);
        }
        Value out = Value::forDimsUninit(catnames.dims(), ValueType::LOGICAL, mr);
        keel::u8 *dst = out.logicalSpanMut().data();
        for (keel::usize i = 0u; i < catnames.numel(); ++i)
            dst[i] = (!strings::isMissing(catnames, i) && hasName(strings::elemRef(catnames, i))) ? 1u : 0u;
        return out;
    }
    if (catnames.isCell()) {
        Value out = Value::forDimsUninit(catnames.dims(), ValueType::LOGICAL, mr);
        keel::u8 *dst = out.logicalSpanMut().data();
        for (keel::usize i = 0u; i < catnames.numel(); ++i) {
            const Value &el = cells::at(catnames, i);
            if (!el.isText())
                throw Error("iscategory: cell elements must be text", 0, 0, "iscategory", "", "numkit:iscategory:badNames");
            const bool miss = el.isString() && strings::isMissing(el, 0u);
            dst[i] = (!miss && hasName(el.asStringRef())) ? 1u : 0u;
        }
        return out;
    }
    if (catnames.isChar()) {
        const keel::usize nr = catnames.dims().rows(), nc = catnames.dims().cols();
        if (nr <= 1u)
            return Value::logicalScalar(hasName(catnames.asStringRef()), mr);
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::Array<keel::String> names = TablePayload::extractNames(catnames, "iscategory", "catnames", scratch.allocator());
        Value out = Value::matrix(names.size(), 1u, ValueType::LOGICAL, mr);
        keel::u8 *dst = out.logicalSpanMut().data();
        for (keel::usize i = 0u; i < names.size(); ++i)
            dst[i] = hasName(names[i].as_ref()) ? 1u : 0u;
        keel::unused(nc);
        return out;
    }
    throw Error("iscategory: second argument must be text or a cell array of text",
                0, 0, "iscategory", "", "numkit:iscategory:badNames");
}

Value addcats(const Value &c, const Value &newcats, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    const detail::CatSchema *s = detail::requireCategorical(c, "addcats");
    keel::Allocator *alloc = detail::effAlloc(mr);
    keel::Array<keel::String> adds = TablePayload::extractNames(newcats, "addcats", "newcats", alloc);

    keel::String beforeCat(alloc), afterCat(alloc);
    bool hasBefore = false, hasAfter = false;
    if (!opts.empty()) {
        argcheck::ArgParser(opts, "addcats", 3u)
            .unknownTag("unknownOption")
            .parse(
                argcheck::optCustom("Before", [&](const Value &val) {
                    beforeCat = allocSingleTextName(val, "addcats", alloc);
                    hasBefore = true;
                }),
                argcheck::optCustom("After", [&](const Value &val) {
                    afterCat = allocSingleTextName(val, "addcats", alloc);
                    hasAfter = true;
                }));
    }
    if (hasBefore && hasAfter)
        throw Error("addcats: cannot specify both 'Before' and 'After'", 0, 0, "addcats", "", "numkit:addcats:bothPos");
    const bool ordinal = s && s->isOrdinal;
    if (ordinal && !hasBefore && !hasAfter)
        throw Error("addcats: ordinal categorical array requires 'Before' or 'After'",
                    0, 0, "addcats", "", "numkit:addcats:ordinalMissingPos");

    const keel::usize oldM = s ? s->categories.size() : 0u;
    keel::usize insertPos = oldM;
    if (hasBefore) {
        const keel::i32 idx = s ? s->findCategory(beforeCat.as_ref()) : -1;
        if (idx < 0)
            throw Error("addcats: 'Before' category not found", 0, 0, "addcats", "", "numkit:addcats:unknownAnchor");
        insertPos = keel::as<keel::usize>(idx);
    } else if (hasAfter) {
        const keel::i32 idx = s ? s->findCategory(afterCat.as_ref()) : -1;
        if (idx < 0)
            throw Error("addcats: 'After' category not found", 0, 0, "addcats", "", "numkit:addcats:unknownAnchor");
        insertPos = keel::as<keel::usize>(idx) + 1u;
    }

    auto ns = makeEmptySchema(alloc);
    ns->isOrdinal = s && s->isOrdinal;
    ns->isProtected = s && s->isProtected;
    for (keel::usize i = 0u; i < insertPos; ++i)
        ns->categories.push_back(s->categories[i].clone(alloc));
    for (keel::usize i = 0u; i < adds.size(); ++i) {
        if (adds[i].empty() || (s && s->findCategory(adds[i].as_ref()) >= 0) || ns->findCategory(adds[i].as_ref()) >= 0)
            throw Error("addcats: new category names must be non-empty, unique, and distinct from existing categories",
                        0, 0, "addcats", "", "numkit:addcats:duplicateName");
        ns->categories.push_back(adds[i].clone(alloc));
    }
    for (keel::usize i = insertPos; i < oldM; ++i)
        ns->categories.push_back(s->categories[i].clone(alloc));

    keel::Array<keel::u32> codes = readCodes(c, alloc);
    const keel::u32 shift = keel::as<keel::u32>(adds.size());
    for (keel::usize i = 0u; i < codes.size(); ++i) {
        if (codes[i] > insertPos)
            codes[i] += shift;
    }
    return rebuildCategorical(c, keel::move(ns), codes.as_ref(), mr);
}

Value removecats(const Value &c, const Value &oldcats, keel::Allocator *mr)
{
    const detail::CatSchema *s = detail::requireCategorical(c, "removecats");
    keel::Allocator *alloc = detail::effAlloc(mr);
    const keel::usize oldM = s ? s->categories.size() : 0u;
    keel::Array<keel::u32> codes = readCodes(c, alloc);
    keel::Array<keel::u8> keep(oldM, keel::u8{1u}, alloc);

    if (oldcats.isUnset()) {
        keep.assign(oldM, keel::u8{0u});
        for (keel::u32 code : codes) {
            if (code >= 1u && code <= oldM)
                keep[code - 1u] = keel::u8{1u};
        }
    } else {
        keel::Array<keel::String> drop = TablePayload::extractNames(oldcats, "removecats", "oldcats", alloc);
        for (const auto &nm : drop) {
            const keel::i32 idx = s ? s->findCategory(nm.as_ref()) : -1;
            if (idx >= 0)
                keep[keel::as<keel::usize>(idx)] = keel::u8{0u};
        }
    }

    auto ns = makeEmptySchema(alloc);
    ns->isOrdinal = s && s->isOrdinal;
    ns->isProtected = s && s->isProtected;
    keel::Array<keel::u32> mapOldToNew(oldM + 1u, keel::u32{0u}, alloc);
    for (keel::usize i = 0u; i < oldM; ++i) {
        if (keep[i]) {
            ns->categories.push_back(s->categories[i].clone(alloc));
            mapOldToNew[i + 1u] = keel::as<keel::u32>(ns->categories.size());
        }
    }
    for (keel::usize i = 0u; i < codes.size(); ++i)
        codes[i] = (codes[i] <= oldM) ? mapOldToNew[codes[i]] : 0u;
    return rebuildCategorical(c, keel::move(ns), codes.as_ref(), mr);
}

Value renamecats(const Value &c, const Value &a, const Value &b, keel::Allocator *mr)
{
    const detail::CatSchema *s = detail::requireCategorical(c, "renamecats");
    keel::Allocator *alloc = detail::effAlloc(mr);
    const keel::usize oldM = s ? s->categories.size() : 0u;
    auto ns = makeEmptySchema(alloc);
    ns->isOrdinal = s && s->isOrdinal;
    ns->isProtected = s && s->isProtected;
    for (keel::usize i = 0u; i < oldM; ++i)
        ns->categories.push_back(s->categories[i].clone(alloc));

    if (b.isUnset()) {
        keel::Array<keel::String> newNames = TablePayload::extractNames(a, "renamecats", "newnames", alloc);
        if (newNames.size() != oldM)
            throw Error("renamecats: number of new names must match number of categories",
                        0, 0, "renamecats", "", "numkit:renamecats:nameCountMismatch");
        for (keel::usize i = 0u; i < oldM; ++i)
            ns->categories[i] = keel::move(newNames[i]);
    } else {
        keel::Array<keel::String> oldNames = TablePayload::extractNames(a, "renamecats", "oldnames", alloc);
        keel::Array<keel::String> newNames = TablePayload::extractNames(b, "renamecats", "newnames", alloc);
        if (oldNames.size() != newNames.size())
            throw Error("renamecats: oldnames and newnames must have the same length",
                        0, 0, "renamecats", "", "numkit:renamecats:nameCountMismatch");
        for (keel::usize k = 0u; k < oldNames.size(); ++k) {
            const keel::i32 idx = s ? s->findCategory(oldNames[k].as_ref()) : -1;
            if (idx < 0)
                throw Error("renamecats: category to rename not found",
                            0, 0, "renamecats", "", "numkit:renamecats:unknownCategory");
            ns->categories[keel::as<keel::usize>(idx)] = keel::move(newNames[k]);
        }
    }

    for (keel::usize i = 0u; i < oldM; ++i) {
        if (ns->categories[i].empty())
            throw Error("renamecats: category names cannot be empty", 0, 0, "renamecats", "", "numkit:renamecats:emptyName");
        for (keel::usize j = i + 1u; j < oldM; ++j) {
            if (ns->categories[i] == ns->categories[j])
                throw Error("renamecats: duplicate category name", 0, 0, "renamecats", "", "numkit:renamecats:duplicateName");
        }
    }
    keel::Array<keel::u32> codes = readCodes(c, alloc);
    return rebuildCategorical(c, keel::move(ns), codes.as_ref(), mr);
}

Value reordercats(const Value &c, const Value &neworder, keel::Allocator *mr)
{
    const detail::CatSchema *s = detail::requireCategorical(c, "reordercats");
    keel::Allocator *alloc = detail::effAlloc(mr);
    const keel::usize oldM = s ? s->categories.size() : 0u;
    auto ns = makeEmptySchema(alloc);
    ns->isOrdinal = s && s->isOrdinal;
    ns->isProtected = s && s->isProtected;

    if (neworder.isUnset()) {
        for (keel::usize i = 0u; i < oldM; ++i)
            ns->categories.push_back(s->categories[i].clone(alloc));
        keel::sort(ns->categories.begin(), ns->categories.end());
    } else {
        keel::Array<keel::String> ord = TablePayload::extractNames(neworder, "reordercats", "neworder", alloc);
        if (ord.size() != oldM)
            throw Error("reordercats: neworder must contain all existing categories",
                        0, 0, "reordercats", "", "numkit:reordercats:invalidOrder");
        keel::Array<keel::u8> seen(oldM, keel::u8{0u}, alloc);
        for (const auto &nm : ord) {
            const keel::i32 idx = s ? s->findCategory(nm.as_ref()) : -1;
            if (idx < 0 || seen[keel::as<keel::usize>(idx)])
                throw Error("reordercats: neworder must be a permutation of existing categories",
                            0, 0, "reordercats", "", "numkit:reordercats:invalidOrder");
            seen[keel::as<keel::usize>(idx)] = keel::u8{1u};
            ns->categories.push_back(s->categories[keel::as<keel::usize>(idx)].clone(alloc));
        }
    }

    keel::Array<keel::u32> mapOldToNew(oldM + 1u, keel::u32{0u}, alloc);
    for (keel::usize i = 0u; i < oldM; ++i) {
        const keel::i32 nIdx = ns->findCategory(s->categories[i].as_ref());
        mapOldToNew[i + 1u] = (nIdx >= 0) ? keel::as<keel::u32>(nIdx + 1) : 0u;
    }
    keel::Array<keel::u32> codes = readCodes(c, alloc);
    for (keel::usize i = 0u; i < codes.size(); ++i)
        codes[i] = (codes[i] <= oldM) ? mapOldToNew[codes[i]] : 0u;
    return rebuildCategorical(c, keel::move(ns), codes.as_ref(), mr);
}

Value mergecats(const Value &c, const Value &oldcats, const Value &newcat, keel::Allocator *mr)
{
    const detail::CatSchema *s = detail::requireCategorical(c, "mergecats");
    keel::Allocator *alloc = detail::effAlloc(mr);
    const keel::usize oldM = s ? s->categories.size() : 0u;
    keel::Array<keel::String> toMerge = TablePayload::extractNames(oldcats, "mergecats", "oldcats", alloc);
    if (toMerge.empty())
        throw Error("mergecats: at least one category must be specified", 0, 0, "mergecats", "", "numkit:mergecats:empty");

    keel::Array<keel::usize> mergeIdx(alloc);
    keel::Array<keel::u8> isMerged(oldM, keel::u8{0u}, alloc);
    for (const auto &nm : toMerge) {
        const keel::i32 idx = s ? s->findCategory(nm.as_ref()) : -1;
        if (idx < 0)
            throw Error("mergecats: category not found", 0, 0, "mergecats", "", "numkit:mergecats:unknownCategory");
        const keel::usize uidx = keel::as<keel::usize>(idx);
        if (!isMerged[uidx]) {
            isMerged[uidx] = keel::u8{1u};
            mergeIdx.push_back(uidx);
        }
    }

    if (s && s->isOrdinal && mergeIdx.size() > 1u) {
        keel::Array<keel::usize> sorted = mergeIdx.clone(alloc);
        keel::sort(sorted.begin(), sorted.end());
        if (sorted[sorted.size() - 1u] - sorted[0] + 1u != sorted.size())
            throw Error("mergecats: categories merged in an ordinal categorical array must be consecutive",
                        0, 0, "mergecats", "", "numkit:mergecats:nonConsecutiveOrdinal");
    }

    const keel::usize anchorIdx = (s && s->isOrdinal)
        ? *keel::min_element(mergeIdx.begin(), mergeIdx.end())
        : mergeIdx[0];
    const keel::String mergedName = (!newcat.isUnset() && !newcat.isEmpty())
        ? allocSingleTextName(newcat, "mergecats", alloc)
        : toMerge[0].clone(alloc);

    auto ns = makeEmptySchema(alloc);
    ns->isOrdinal = s && s->isOrdinal;
    ns->isProtected = s && s->isProtected;
    keel::Array<keel::u32> mapOldToNew(oldM + 1u, keel::u32{0u}, alloc);
    keel::u32 mergedNewCode = 0u;
    for (keel::usize i = 0u; i < oldM; ++i) {
        if (i == anchorIdx) {
            ns->categories.push_back(mergedName.clone(alloc));
            mergedNewCode = keel::as<keel::u32>(ns->categories.size());
            mapOldToNew[i + 1u] = mergedNewCode;
        } else if (!isMerged[i]) {
            if (s->categories[i] == mergedName)
                throw Error("mergecats: target category name duplicates an unmerged category",
                            0, 0, "mergecats", "", "numkit:mergecats:duplicateName");
            ns->categories.push_back(s->categories[i].clone(alloc));
            mapOldToNew[i + 1u] = keel::as<keel::u32>(ns->categories.size());
        }
    }
    for (keel::usize uidx : mergeIdx)
        mapOldToNew[uidx + 1u] = mergedNewCode;

    keel::Array<keel::u32> codes = readCodes(c, alloc);
    for (keel::usize i = 0u; i < codes.size(); ++i)
        codes[i] = (codes[i] <= oldM) ? mapOldToNew[codes[i]] : 0u;
    return rebuildCategorical(c, keel::move(ns), codes.as_ref(), mr);
}

Value categoricalEmpty(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    keel::Allocator *alloc = detail::effAlloc(mr);
    Dims d(keel::usize{0u}, keel::usize{0u});
    if (!args.empty()) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::Array<keel::usize> dims = parseDimsArgsND(args, "categorical.empty", scratch.allocator());
        stripTrailingOnes(dims);
        d = Dims(dims.data(), keel::as<keel::i32>(dims.size()));
    }
    if (d.numel() != 0u)
        throw Error("categorical.empty: at least one dimension must be 0",
                    0, 0, "categorical.empty", "", "numkit:categorical:emptyNonZero");
    keel::Array<keel::u32> codes(alloc);
    return detail::makeCategoricalArray(d, makeEmptySchema(alloc), codes, mr);
}

namespace detail {
namespace {

keel::Arc<CatSchema> catSchemaArc(const Value &c)
{
    if (objects::count(c) > 0u) {
        if (const auto *el = catElem(c, 0u); el && el->schema) return el->schema;
    }
    if (const auto *meta = objects::metaConst(c)) {
        if (const auto *cm = static_cast<const CatElemPayload *>(meta); cm->schema) return cm->schema;
    }
    return {};
}

void collectIndicatorTexts(const Value &ind, keel::Array<keel::String> &out, keel::Allocator *alloc)
{
    if (ind.isString()) {
        for (keel::usize i = 0u; i < ind.numel(); ++i)
            if (!strings::isMissing(ind, i)) out.push_back(strings::elem(ind, i).clone(alloc));
        return;
    }
    if (ind.isChar()) {
        if (ind.dims().rows() <= 1u) {
            out.push_back(keel::String(ind.asStringRef(), alloc));
            return;
        }
        const keel::usize nr = ind.dims().rows(), nc = ind.dims().cols();
        const keel::ArrayRef<char> cd = ind.span<char>();
        for (keel::usize r = 0u; r < nr; ++r) {
            keel::String s(alloc);
            for (keel::usize c = 0u; c < nc; ++c) s.push_back(cd[r + c * nr]);
            while (!s.empty() && s[s.size() - 1u] == ' ') s.pop_back();
            out.push_back(keel::move(s));
        }
        return;
    }
    if (ind.isCell()) {
        for (keel::usize i = 0u; i < ind.numel(); ++i) collectIndicatorTexts(cells::at(ind, i), out, alloc);
        return;
    }
    if (ind.isObject() && objects::classNameRef(ind) == "categorical") {
        for (keel::usize i = 0u; i < ind.numel(); ++i) {
            const auto *el = catElem(ind, i);
            if (el && el->schema && el->code >= 1u && el->code <= el->schema->categories.size())
                out.push_back(el->schema->categories[el->code - 1u].clone(alloc));
        }
        return;
    }
    throw Error("standardizeMissing: indicator for categorical must be text or categorical",
                0, 0, "standardizeMissing", "", "numkit:standardizeMissing:badIndicator");
}

Value catDummyvar(const Value &self, keel::Allocator *mr)
{
    if (!self.dims().isVector() && !self.isScalar() && !self.isEmpty())
        throw Error("dummyvar: categorical input must be a vector", 0, 0, "dummyvar", "", "numkit:dummyvar:notVector");
    if (self.isEmpty()) return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    keel::Arc<CatSchema> schema = catSchemaArc(self);
    const keel::usize n = self.numel(), k = schema ? schema->categories.size() : 0u;
    Value out = Value::matrix(n, k, ValueType::DOUBLE, mr);
    if (k == 0u) return out;
    keel::f64 *dst = out.dataMut<keel::f64>();
    for (keel::usize i = 0u; i < n; ++i) {
        const auto *el = catElem(self, i);
        const keel::u32 code = el ? el->code : 0u;
        if (code == 0u || code > k) {
            for (keel::usize j = 0u; j < k; ++j) dst[i + j * n] = keel::kNaN;
        } else {
            dst[i + (code - 1u) * n] = 1.0;
        }
    }
    return out;
}

Value catTabulate(const Value &self, keel::Allocator *mr)
{
    if (!self.dims().isVector() && !self.isScalar() && !self.isEmpty())
        throw Error("tabulate: categorical input must be a vector", 0, 0, "tabulate", "", "numkit:tabulate:notVector");
    keel::Arc<CatSchema> schema = catSchemaArc(self);
    const keel::usize k = schema ? schema->categories.size() : 0u;
    if (k == 0u) return cells::create(0u, 3u, mr);
    keel::Allocator *alloc = effAlloc(mr);
    keel::Array<keel::usize> cnt(k, keel::usize{0u}, alloc);
    keel::usize totalDefined = 0u;
    for (keel::usize i = 0u; i < self.numel(); ++i) {
        const auto *el = catElem(self, i);
        if (el && el->code >= 1u && el->code <= k) { ++cnt[el->code - 1u]; ++totalDefined; }
    }
    return cells::fromGrid(k, 3u, mr, [&](keel::usize r, keel::usize c) {
        if (c == 0u) return Value::fromString(schema->categories[r], mr);
        if (c == 1u) return Value::scalar(keel::as<keel::f64>(cnt[r]), mr);
        return Value::scalar(totalDefined > 0u ? (keel::as<keel::f64>(cnt[r]) * 100.0 / keel::as<keel::f64>(totalDefined)) : 0.0, mr);
    });
}

void catRmmissing(const Value &self, keel::ArrayRef<Value> args, keel::usize nargout,
                  keel::MutArrayRef<Value> out, CallContext &ctx)
{
    argcheck::checkNargout(nargout, 2u, "rmmissing");
    keel::Allocator *mr = ctxAlloc(ctx.engine);
    keel::Allocator *alloc = effAlloc(mr);
    keel::Arc<CatSchema> schema = catSchemaArc(self);
    const keel::usize kCats = schema ? schema->categories.size() : 0u;

    keel::i32 dim = 1;
    bool hasDim = false;
    keel::usize idx = 0u;
    if (!args.empty() && !args[0].isText()) {
        dim = argcheck::dimArg(args[0], "rmmissing");
        if (dim > 2) throw Error("rmmissing: dimension must be 1 or 2", 0, 0, "rmmissing", "", "numkit:rmmissing:badDim");
        hasDim = true;
        idx = 1u;
    }
    keel::usize minNumMissing = 1u;
    argcheck::ArgParser(args.slice(idx), "rmmissing", 2u)
        .unknownTag("unknownOption")
        .parse(argcheck::optSize(minNumMissing, "MinNumMissing", 1.0));
    if (minNumMissing < 1u) minNumMissing = 1u;

    auto isMissAt = [&](keel::usize lin) { const auto *el = catElem(self, lin); return !el || el->code == 0u || el->code > kCats; };
    auto codeAt = [&](keel::usize lin) { const auto *el = catElem(self, lin); return (el && el->code <= kCats) ? el->code : 0u; };

    const keel::usize r = self.dims().rows(), c = self.dims().cols();
    if (self.isEmpty()) {
        out[0] = makeCategoricalArray(self.dims(), schema, keel::Array<keel::u32>(alloc), mr);
        if (nargout >= 2u) out[1] = Value::forDims(self.dims(), ValueType::LOGICAL, mr);
        return;
    }
    if (self.dims().isVector() || self.isScalar()) {
        const keel::usize n = self.numel();
        keel::Array<keel::u32> kept(alloc);
        Value tf = Value::forDims(self.dims(), ValueType::LOGICAL, mr);
        keel::u8 *tfd = tf.logicalSpanMut().data();
        for (keel::usize i = 0u; i < n; ++i) {
            const bool miss = isMissAt(i);
            tfd[i] = miss ? keel::u8{1} : keel::u8{0};
            if (!miss) kept.push_back(codeAt(i));
        }
        out[0] = makeCategoricalArray((r == 1u && c >= 1u) ? Dims(1u, kept.size()) : Dims(kept.size(), 1u), schema, kept, mr);
        if (nargout >= 2u) out[1] = keel::move(tf);
        return;
    }
    if (!hasDim) dim = 1;
    keel::Array<keel::usize> keepIdx(alloc);
    const keel::usize major = (dim == 1) ? r : c, minor = (dim == 1) ? c : r;
    Value tf = (dim == 1) ? Value::matrix(r, 1u, ValueType::LOGICAL, mr) : Value::matrix(1u, c, ValueType::LOGICAL, mr);
    keel::u8 *tfd = tf.logicalSpanMut().data();
    for (keel::usize a = 0u; a < major; ++a) {
        keel::usize mCnt = 0u;
        for (keel::usize b = 0u; b < minor; ++b)
            if (isMissAt((dim == 1) ? (a + b * r) : (b + a * r))) ++mCnt;
        tfd[a] = (mCnt >= minNumMissing) ? keel::u8{1} : keel::u8{0};
        if (mCnt < minNumMissing) keepIdx.push_back(a);
    }
    keel::Array<keel::u32> keptCodes(alloc);
    keptCodes.reserve(keepIdx.size() * minor);
    if (dim == 1) {
        for (keel::usize col = 0u; col < c; ++col)
            for (keel::usize k = 0u; k < keepIdx.size(); ++k) keptCodes.push_back(codeAt(keepIdx[k] + col * r));
        out[0] = makeCategoricalArray(Dims(keepIdx.size(), c), schema, keptCodes, mr);
    } else {
        for (keel::usize k = 0u; k < keepIdx.size(); ++k)
            for (keel::usize row = 0u; row < r; ++row) keptCodes.push_back(codeAt(row + keepIdx[k] * r));
        out[0] = makeCategoricalArray(Dims(r, keepIdx.size()), schema, keptCodes, mr);
    }
    if (nargout >= 2u) out[1] = keel::move(tf);
}

Value catStandardizeMissing(const Value &self, const Value &ind, keel::Allocator *mr)
{
    keel::Allocator *alloc = effAlloc(mr);
    keel::Arc<CatSchema> schema = catSchemaArc(self);
    const keel::usize kCats = schema ? schema->categories.size() : 0u;
    keel::Array<keel::String> indTexts(alloc);
    collectIndicatorTexts(ind, indTexts, alloc);
    keel::Array<keel::u32> codes(self.numel(), 0u, alloc);
    for (keel::usize i = 0u; i < self.numel(); ++i) {
        const auto *el = catElem(self, i);
        keel::u32 code = (el && el->code <= kCats) ? el->code : 0u;
        if (code >= 1u && schema) {
            const keel::StringRef catName = schema->categories[code - 1u].as_ref();
            for (const auto &t : indTexts) {
                if (t.as_ref() == catName) { code = 0u; break; }
            }
        }
        codes[i] = code;
    }
    return makeCategoricalArray(self.dims(), schema, codes, mr);
}

} // namespace

void attachCategoricalCleaningMethods(BuiltinClass &cls)
{
    keel::Allocator *ca = cls.name.allocator() ? cls.name.allocator() : keel::default_allocator();
    cls.methods.put(keel::String::from("dummyvar", ca), [](Value &s, keel::ArrayRef<Value>, keel::usize no, keel::MutArrayRef<Value> o, CallContext &c) {
        argcheck::checkNargout(no, 1u, "dummyvar"); o[0] = catDummyvar(s, ctxAlloc(c.engine)); });
    cls.methods.put(keel::String::from("tabulate", ca), [](Value &s, keel::ArrayRef<Value>, keel::usize no, keel::MutArrayRef<Value> o, CallContext &c) {
        argcheck::checkNargout(no, 1u, "tabulate"); o[0] = catTabulate(s, ctxAlloc(c.engine)); });
    cls.methods.put(keel::String::from("rmmissing", ca), [](Value &s, keel::ArrayRef<Value> a, keel::usize no, keel::MutArrayRef<Value> o, CallContext &c) {
        catRmmissing(s, a, no, o, c); });
    cls.methods.put(keel::String::from("standardizeMissing", ca), [](Value &s, keel::ArrayRef<Value> a, keel::usize no, keel::MutArrayRef<Value> o, CallContext &c) {
        argcheck::checkNargin(1u + a.size(), 2u, 2u, "standardizeMissing"); argcheck::checkNargout(no, 1u, "standardizeMissing");
        o[0] = catStandardizeMissing(s, a[0], ctxAlloc(c.engine)); });
}

} // namespace detail
} // namespace numkit::table
