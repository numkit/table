// src/table_methods.cpp
//
// Table/timetable methods (head, tail, sortrows, topkrows, summary, rmmissing,
// groupsummary, ismissing, varfun, rowfun) and BuiltinClass registration.
#include "table_internal.hpp"

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/object.hpp>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/string_ops.hpp>

namespace numkit::table {

namespace {

const TablePayload *requireMethodTable(const Value &v, keel::StringRef fn)
{
    const TablePayload *p = detail::tableCst(v);
    if (!p)
        throw Error(keel::format("{}: input must be a table", fn),
                    0, 0, fn, "", keel::format("numkit:{}:notATable", fn));
    return p;
}

keel::Array<keel::usize> sortOrderImpl(const TablePayload *p,
                                       const Value *varsArg,
                                       const Value *dirArg,
                                       bool defaultDesc,
                                       keel::StringRef fn,
                                       keel::Allocator *alloc)
{
    keel::Array<keel::usize> sortCols(alloc);
    keel::Array<keel::u8> descend(alloc);
    bool sortByRowNames = false;
    if (!varsArg || varsArg->isEmpty()) {
        sortCols.resize(p->width());
        keel::iota(sortCols.begin(), sortCols.end(), keel::usize{0});
    } else if (varsArg->isText() && varsArg->toString().equals_ignore_ascii_case("RowNames")) {
        sortByRowNames = true;
    } else {
        sortCols = detail::resolveTableSubscript(*varsArg, p->width(), p->varNames, true, fn);
    }
    if (dirArg && !dirArg->isEmpty()) {
        if (detail::isSingleText(*dirArg)) {
            const keel::String d = dirArg->toString();
            if (!d.equals_ignore_ascii_case("ComparisonMethod"))
                defaultDesc = d.equals_ignore_ascii_case("descend");
        } else if (dirArg->isCell() || dirArg->isString()) {
            auto dirs = TablePayload::extractNames(*dirArg, fn, "direction", alloc);
            for (const auto &d : dirs)
                descend.push_back(d.equals_ignore_ascii_case("descend") ? 1u : 0u);
        }
    }
    while (descend.size() < sortCols.size())
        descend.push_back(defaultDesc ? 1u : 0u);

    keel::Array<keel::usize> ord(alloc);
    ord.resize(p->nrows);
    keel::iota(ord.begin(), ord.end(), keel::usize{0});
    keel::stable_sort(ord.begin(), ord.end(), [&](keel::usize a, keel::usize b) {
        if (sortByRowNames && !p->rowNames.empty()) {
            const keel::i32 cmp = p->rowNames[a] < p->rowNames[b] ? -1 : (p->rowNames[a] > p->rowNames[b] ? 1 : 0);
            return defaultDesc ? (cmp > 0) : (cmp < 0);
        }
        for (keel::usize k = 0u; k < sortCols.size(); ++k) {
            const keel::i32 cmp = detail::compareColumnRows(p->cols[sortCols[k]], a, b);
            if (cmp != 0)
                return descend[k] ? (cmp > 0) : (cmp < 0);
        }
        return false;
    });
    return ord;
}

Value buildSortIndex(keel::ArrayRef<keel::usize> ord, keel::Allocator *mr)
{
    Value idx = Value::matrix(ord.size(), 1u, ValueType::DOUBLE, mr);
    for (keel::usize i = 0u; i < ord.size(); ++i)
        idx.dataMut<keel::f64>()[i] = keel::as<keel::f64>(ord[i] + 1u);
    return idx;
}

void methodSummary(Value &self, keel::ArrayRef<Value>, keel::usize nargout,
                   keel::MutArrayRef<Value> out, CallContext &ctx)
{
    const TablePayload *p = detail::tableCst(self);
    keel::Allocator *mr = detail::ctxAlloc(ctx.engine);
    keel::Allocator *alloc = detail::effAlloc(mr);
    Value s = structs::create(mr);
    for (keel::usize j = 0u; j < p->width(); ++j) {
        const Value &col = p->cols[j];
        Value vs = structs::create(mr);
        Value sz = Value::matrix(1u, 2u, ValueType::DOUBLE, mr);
        sz.dataMut<keel::f64>()[0] = keel::as<keel::f64>(col.dims().rows());
        sz.dataMut<keel::f64>()[1] = keel::as<keel::f64>(col.dims().cols());
        structs::fieldMut(vs, "Size") = keel::move(sz);
        structs::fieldMut(vs, "Type") = col.isObject()
                         ? Value::fromString(objects::classNameRef(col), mr)
                         : Value::fromString(mtypeName(col.type()), mr);
        if (col.isNumeric() && col.numel() > 0u) {
            keel::f64 mn = keel::kInf, mx = -keel::kInf;
            keel::Array<keel::f64> vals(alloc);
            vals.reserve(col.numel());
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            const auto cv = coerce::viewDouble(col, scratch);
            for (keel::usize i = 0u; i < col.numel(); ++i) {
                const keel::f64 d = cv[i];
                if (!keel::is_nan(d)) {
                    mn = keel::min(mn, d);
                    mx = keel::max(mx, d);
                    vals.push_back(d);
                }
            }
            if (!vals.empty()) {
                keel::sort(vals.begin(), vals.end());
                const keel::usize mid = vals.size() / 2u;
                const keel::f64 med = (vals.size() % 2u == 1u) ? vals[mid] : 0.5 * (vals[mid - 1u] + vals[mid]);
                structs::fieldMut(vs, "Min") = Value::scalar(mn, mr);
                structs::fieldMut(vs, "Median") = Value::scalar(med, mr);
                structs::fieldMut(vs, "Max") = Value::scalar(mx, mr);
            }
        }
        structs::fieldMut(s, p->varNames[j]) = keel::move(vs);
    }
    if (nargout > 0u && !out.empty()) out[0] = keel::move(s);
}

void methodRmmissing(Value &self, keel::ArrayRef<Value> args, keel::usize nargout,
                     keel::MutArrayRef<Value> out, CallContext &ctx)
{
    const TablePayload *p = detail::tableCst(self);
    keel::Allocator *mr = detail::ctxAlloc(ctx.engine);
    keel::Allocator *alloc = detail::effAlloc(mr);
    keel::Array<keel::usize> checkCols(alloc);
    keel::usize minNumMissing = 1u;
    argcheck::ArgParser(args, "rmmissing", 2u)
        .unknownTag("unknownOption")
        .parse(
            argcheck::optCustom("DataVariables", [&](const Value &val) {
                checkCols = detail::resolveTableSubscript(val, p->width(), p->varNames, true, "rmmissing");
            }),
            argcheck::optSize(minNumMissing, "MinNumMissing", 1.0));
    if (checkCols.empty()) {
        checkCols.resize(p->width());
        keel::iota(checkCols.begin(), checkCols.end(), keel::usize{0});
    }
    auto isCellMissing = [&](const Value &col, keel::usize r) -> bool {
        const keel::usize nr = col.dims().rows(), nc = col.dims().cols();
        if (r >= nr || nc == 0u) return false;
        if (col.isNumeric()) {
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            const auto cv = coerce::viewDouble(col, scratch);
            for (keel::usize cc = 0u; cc < nc; ++cc)
                if (keel::is_nan(cv[r + cc * nr])) return true;
            return false;
        }
        if (col.isString()) {
            for (keel::usize cc = 0u; cc < nc; ++cc)
                if (strings::elem(col, r + cc * nr).empty()) return true;
            return false;
        }
        if (col.isCell()) {
            for (keel::usize cc = 0u; cc < nc; ++cc) {
                const Value &el = cells::at(col, r + cc * nr);
                if (el.isEmpty() || (el.isText() && el.toString().empty())
                    || (el.isNumeric() && el.isScalar() && keel::is_nan(el.toScalar())))
                    return true;
            }
        }
        return false;
    };
    keel::Array<keel::usize> keepRows(alloc);
    keepRows.reserve(p->nrows);
    Value tfRemoved = Value::matrix(p->nrows, 1u, ValueType::LOGICAL, mr);
    for (keel::usize r = 0u; r < p->nrows; ++r) {
        keel::usize nMiss = 0u;
        for (keel::usize ci : checkCols)
            if (ci < p->cols.size() && isCellMissing(p->cols[ci], r)) ++nMiss;
        tfRemoved.logicalSpanMut().data()[r] = (nMiss >= minNumMissing) ? 1u : 0u;
        if (nMiss < minNumMissing) keepRows.push_back(r);
    }
    out[0] = makeTableValue(detail::sliceTableRows(p, keepRows.as_ref(), mr), mr);
    if (nargout >= 2u && out.size() >= 2u) out[1] = keel::move(tfRemoved);
}

void methodIsmissing(Value &self, keel::ArrayRef<Value>, keel::usize,
                     keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    keel::Allocator *mr = detail::ctxAlloc(ctx.engine);
    if (const TablePayload *p = detail::tableCst(self)) {
        const keel::usize nr = p->nrows, nc = p->width();
        Value tf = Value::matrix(nr, nc, ValueType::LOGICAL, mr);
        keel::u8 *dst = tf.logicalSpanMut().data();
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        for (keel::usize j = 0u; j < nc; ++j) {
            const Value &col = p->cols[j];
            const auto cv = col.isNumeric() ? coerce::viewDouble(col, scratch) : keel::ArrayRef<keel::f64>{};
            for (keel::usize i = 0u; i < nr; ++i) {
                bool miss = false;
                if (col.isNumeric() && i < cv.size()) miss = keel::is_nan(cv[i]);
                else if (col.isString() && i < col.numel()) miss = strings::elem(col, i).empty();
                dst[i + j * nr] = miss ? 1u : 0u;
            }
        }
        outs[0] = keel::move(tf);
        return;
    }
    outs[0] = Value::matrix(0u, 0u, ValueType::LOGICAL, mr);
}

} // namespace

Value head(const Value &t, const Value &kVal, keel::Allocator *mr)
{
    const TablePayload *p = requireMethodTable(t, "head");
    keel::Allocator *alloc = detail::effAlloc(mr);
    keel::usize k = 8u;
    if (!kVal.isEmpty() && !kVal.isUnset()) {
        if (!kVal.isScalar() || !kVal.isNumeric() || kVal.isComplex())
            throw Error("head: k must be a real non-negative integer scalar", 0, 0, "head", "", "numkit:head:badK");
        const keel::f64 kd = kVal.toScalar();
        if (!keel::is_finite(kd) || kd < 0.0 || kd != keel::floor(kd))
            throw Error("head: k must be a non-negative integer", 0, 0, "head", "", "numkit:head:badK");
        k = keel::as<keel::usize>(kd);
    }
    const keel::usize take = keel::min(k, p->nrows);
    keel::Array<keel::usize> rIdx(alloc);
    rIdx.resize(take);
    keel::iota(rIdx.begin(), rIdx.end(), keel::usize{0});
    return makeTableValue(detail::sliceTableRows(p, rIdx.as_ref(), mr), mr);
}

Value tail(const Value &t, const Value &kVal, keel::Allocator *mr)
{
    const TablePayload *p = requireMethodTable(t, "tail");
    keel::Allocator *alloc = detail::effAlloc(mr);
    keel::usize k = 8u;
    if (!kVal.isEmpty() && !kVal.isUnset()) {
        if (!kVal.isScalar() || !kVal.isNumeric() || kVal.isComplex())
            throw Error("tail: k must be a real non-negative integer scalar", 0, 0, "tail", "", "numkit:tail:badK");
        const keel::f64 kd = kVal.toScalar();
        if (!keel::is_finite(kd) || kd < 0.0 || kd != keel::floor(kd))
            throw Error("tail: k must be a non-negative integer", 0, 0, "tail", "", "numkit:tail:badK");
        k = keel::as<keel::usize>(kd);
    }
    const keel::usize take = keel::min(k, p->nrows);
    keel::Array<keel::usize> rIdx(alloc);
    rIdx.resize(take);
    keel::iota(rIdx.begin(), rIdx.end(), p->nrows - take);
    return makeTableValue(detail::sliceTableRows(p, rIdx.as_ref(), mr), mr);
}

void sortrows(const Value &t, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const TablePayload *p = requireMethodTable(t, "sortrows");
    keel::Allocator *alloc = detail::effAlloc(mr);
    const Value *varsArg = opts.size() >= 1u ? &opts[0] : nullptr;
    const Value *dirArg = opts.size() >= 2u ? &opts[1] : nullptr;
    auto ord = sortOrderImpl(p, varsArg, dirArg, false, "sortrows", alloc);
    if (!outs.empty()) outs[0] = makeTableValue(detail::sliceTableRows(p, ord.as_ref(), mr), mr);
    if (outs.size() >= 2u) outs[1] = buildSortIndex(ord.as_ref(), mr);
}

void topkrows(const Value &t, const Value &kVal, keel::ArrayRef<Value> opts,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const TablePayload *p = requireMethodTable(t, "topkrows");
    keel::Allocator *alloc = detail::effAlloc(mr);
    const keel::f64 kd = kVal.toScalar();
    if (kd < 0.0 || kd != keel::floor(kd))
        throw Error("topkrows: k must be a non-negative integer", 0, 0, "topkrows", "", "numkit:topkrows:badK");
    const keel::usize kTake = keel::min(keel::as<keel::usize>(kd), p->nrows);
    const Value *varsArg = nullptr;
    const Value *dirArg = nullptr;
    keel::usize i = 0u;
    if (i < opts.size()) {
        const bool isDirOnly = detail::isSingleText(opts[i])
            && opts[i].toString().is_one_of_ignore_ascii_case({"ascend", "descend"});
        if (!isDirOnly) varsArg = &opts[i++];
    }
    if (i < opts.size()) dirArg = &opts[i];
    auto ord = sortOrderImpl(p, varsArg, dirArg, true, "topkrows", alloc);
    ord.resize(kTake);
    if (!outs.empty()) outs[0] = makeTableValue(detail::sliceTableRows(p, ord.as_ref(), mr), mr);
    if (outs.size() >= 2u) outs[1] = buildSortIndex(ord.as_ref(), mr);
}

namespace detail {

static void populateTableClass(BuiltinClass &cls, bool isTimetable)
{
    cls.name = keel::String::from(isTimetable ? "timetable" : "table");
    if (isTimetable) {
        cls.construct = [](keel::ArrayRef<Value> args, CallContext &cctx) -> Value {
            return makeTimetableWithEnv(args, cctx.engine, cctx.env, ctxAlloc(cctx.engine));
        };
    } else {
        cls.construct = [](keel::ArrayRef<Value> args, CallContext &cctx) -> Value {
            return makeTableWithEnv(args, cctx.engine, cctx.env, ctxAlloc(cctx.engine));
        };
    }
    initTableProps(cls);
    initTableIndexingAndOps(cls);

    cls.methods.put(keel::String::from("head"), [](Value &self, keel::ArrayRef<Value> args, keel::usize,
                                                    keel::MutArrayRef<Value> out, CallContext &cctx) {
        out[0] = head(self, args.empty() ? Value() : args[0], ctxAlloc(cctx.engine));
    });
    cls.methods.put(keel::String::from("tail"), [](Value &self, keel::ArrayRef<Value> args, keel::usize,
                                                    keel::MutArrayRef<Value> out, CallContext &cctx) {
        out[0] = tail(self, args.empty() ? Value() : args[0], ctxAlloc(cctx.engine));
    });
    cls.methods.put(keel::String::from("sortrows"), [](Value &self, keel::ArrayRef<Value> args, keel::usize nargout,
                                                        keel::MutArrayRef<Value> out, CallContext &cctx) {
        const keel::usize want = keel::min(keel::max<keel::usize>(1u, nargout), out.size());
        sortrows(self, args, keel::MutArrayRef<Value>(out.data(), want), ctxAlloc(cctx.engine));
    });
    cls.methods.put(keel::String::from("topkrows"), [](Value &self, keel::ArrayRef<Value> args, keel::usize nargout,
                                                        keel::MutArrayRef<Value> out, CallContext &cctx) {
        if (args.empty())
            throw Error("topkrows: requires k argument", 0, 0, "topkrows", "", "numkit:topkrows:nargin");
        const keel::usize want = keel::min(keel::max<keel::usize>(1u, nargout), out.size());
        topkrows(self, args[0], args.slice(1u), keel::MutArrayRef<Value>(out.data(), want), ctxAlloc(cctx.engine));
    });
    cls.methods.put(keel::String::from("summary"), &methodSummary);
    cls.methods.put(keel::String::from("rmmissing"), &methodRmmissing);
    detail::attachTableGroupMethods(cls);
    cls.methods.put(keel::String::from("ismissing"), &methodIsmissing);
    cls.methods.put(keel::String::from("innerjoin"), [](Value &self, keel::ArrayRef<Value> args, keel::usize nargout,
                                                         keel::MutArrayRef<Value> out, CallContext &cctx) {
        if (args.empty()) throw Error("innerjoin: requires right table", 0, 0, "innerjoin", "", "numkit:innerjoin:minrhs");
        const keel::usize want = keel::min(keel::max<keel::usize>(1u, nargout), out.size());
        innerjoin(self, args[0], args.slice(1u), keel::MutArrayRef<Value>(out.data(), want), ctxAlloc(cctx.engine));
    });
    cls.methods.put(keel::String::from("join"), [](Value &self, keel::ArrayRef<Value> args, keel::usize nargout,
                                                    keel::MutArrayRef<Value> out, CallContext &cctx) {
        if (args.empty()) throw Error("join: requires right table", 0, 0, "join", "", "numkit:join:minrhs");
        const keel::usize want = keel::min(keel::max<keel::usize>(1u, nargout), out.size());
        join(self, args[0], args.slice(1u), keel::MutArrayRef<Value>(out.data(), want), ctxAlloc(cctx.engine));
    });
    cls.methods.put(keel::String::from("outerjoin"), [](Value &self, keel::ArrayRef<Value> args, keel::usize nargout,
                                                         keel::MutArrayRef<Value> out, CallContext &cctx) {
        if (args.empty()) throw Error("outerjoin: requires right table", 0, 0, "outerjoin", "", "numkit:outerjoin:minrhs");
        const keel::usize want = keel::min(keel::max<keel::usize>(1u, nargout), out.size());
        detail::outerjoinCtx(self, args[0], args.slice(1u), cctx.engine, cctx.env,
                             keel::MutArrayRef<Value>(out.data(), want), ctxAlloc(cctx.engine));
    });
    cls.methods.put(keel::String::from("stack"), [](Value &self, keel::ArrayRef<Value> args, keel::usize nargout,
                                                     keel::MutArrayRef<Value> out, CallContext &cctx) {
        if (args.empty()) throw Error("stack: requires variable selector", 0, 0, "stack", "", "numkit:stack:minrhs");
        const keel::usize want = keel::min(keel::max<keel::usize>(1u, nargout), out.size());
        stack(self, args[0], args.slice(1u), keel::MutArrayRef<Value>(out.data(), want), ctxAlloc(cctx.engine));
    });
    cls.methods.put(keel::String::from("unstack"), [](Value &self, keel::ArrayRef<Value> args, keel::usize nargout,
                                                       keel::MutArrayRef<Value> out, CallContext &cctx) {
        if (args.size() < 2u) throw Error("unstack: requires vars and ivar", 0, 0, "unstack", "", "numkit:unstack:minrhs");
        const keel::usize want = keel::min(keel::max<keel::usize>(1u, nargout), out.size());
        unstack(self, args[0], args[1], args.slice(2u), keel::MutArrayRef<Value>(out.data(), want), ctxAlloc(cctx.engine));
    });
    cls.methods.put(keel::String::from("splitvars"), [](Value &self, keel::ArrayRef<Value> args, keel::usize,
                                                         keel::MutArrayRef<Value> out, CallContext &cctx) {
        out[0] = splitvars(self, args, ctxAlloc(cctx.engine));
    });
    cls.methods.put(keel::String::from("mergevars"), [](Value &self, keel::ArrayRef<Value> args, keel::usize,
                                                         keel::MutArrayRef<Value> out, CallContext &cctx) {
        if (args.empty()) throw Error("mergevars: requires vars", 0, 0, "mergevars", "", "numkit:mergevars:minrhs");
        out[0] = mergevars(self, args[0], args.slice(1u), ctxAlloc(cctx.engine));
    });
    cls.methods.put(keel::String::from("varfun"), [](Value &self, keel::ArrayRef<Value> args, keel::usize,
                                                      keel::MutArrayRef<Value> out, CallContext &cctx) {
        if (args.empty()) throw Error("varfun: requires function handle", 0, 0, "varfun", "", "numkit:varfun:minrhs");
        out[0] = varfun(args[0], self, args.slice(1u), cctx.engine, ctxAlloc(cctx.engine));
    });
    cls.methods.put(keel::String::from("rowfun"), [](Value &self, keel::ArrayRef<Value> args, keel::usize,
                                                      keel::MutArrayRef<Value> out, CallContext &cctx) {
        if (args.empty()) throw Error("rowfun: requires function handle", 0, 0, "rowfun", "", "numkit:rowfun:minrhs");
        out[0] = rowfun(args[0], self, args.slice(1u), cctx.engine, ctxAlloc(cctx.engine));
    });
    if (isTimetable) {
        cls.methods.put(keel::String::from("retime"), [](Value &self, keel::ArrayRef<Value> args, keel::usize,
                                                          keel::MutArrayRef<Value> out, CallContext &cctx) {
            out[0] = retime(self, args.size() >= 1u ? args[0] : Value::fromString("quarterly"),
                            args.size() >= 2u ? args[1] : Value(), {}, ctxAlloc(cctx.engine));
        });
        cls.methods.put(keel::String::from("synchronize"), [](Value &self, keel::ArrayRef<Value> args, keel::usize,
                                                               keel::MutArrayRef<Value> out, CallContext &cctx) {
            out[0] = synchronize(self, args, ctxAlloc(cctx.engine));
        });
    }
}

void registerTableClasses(PluginContext &ctx)
{
    BuiltinClass tbl;
    populateTableClass(tbl, false);
    BuiltinClass tt;
    populateTableClass(tt, true);
    ctx.registerClass(keel::move(tbl));
    ctx.registerClass(keel::move(tt));
    registerCategoricalClass(ctx);
}

} // namespace detail
} // namespace numkit::table
