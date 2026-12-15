// src/table_group_ops.cpp
//
// Table unique, missing-standardization, and group operations:
// allunique, numunique, standardizeMissing, groupcounts, groupsummary, groupfilter, grouptransform.
#include "table_internal.hpp"

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/datatypes.hpp>
#include <numkit/value/value_factory.hpp>

namespace numkit::table::detail {
namespace {

bool isNvKeyEq(const Value &v, keel::StringRef name)
{
    return isSingleText(v) && v.toString().equals_ignore_ascii_case(name);
}

keel::usize countTableUniqueRows(const TablePayload *p, keel::Allocator *alloc)
{
    if (!p || p->nrows == 0u) return 0u;
    if (p->nrows == 1u) return 1u;
    keel::Array<keel::usize> ord(alloc);
    ord.resize(p->nrows);
    keel::iota(ord.begin(), ord.end(), keel::usize{0});
    keel::sort(ord.begin(), ord.end(), [&](keel::usize a, keel::usize b) {
        for (keel::usize c = 0u; c < p->width(); ++c) {
            const keel::i32 cmp = compareColumnRows(p->cols[c], a, b);
            if (cmp != 0) return cmp < 0;
        }
        return false;
    });
    keel::usize uniq = 1u;
    for (keel::usize i = 1u; i < ord.size(); ++i) {
        bool diff = false;
        for (keel::usize c = 0u; c < p->width(); ++c) {
            if (compareColumnRows(p->cols[c], ord[i - 1u], ord[i]) != 0) {
                diff = true;
                break;
            }
        }
        if (diff) ++uniq;
    }
    return uniq;
}

keel::Array<keel::usize> defaultNonGroupNumericCols(const TablePayload *p,
                                                    keel::ArrayRef<keel::usize> groupCols,
                                                    bool numericOnly,
                                                    keel::Allocator *alloc)
{
    keel::Array<keel::u8> isGrp(alloc);
    isGrp.assign(p->width(), 0u);
    for (keel::usize gi : groupCols)
        if (gi < p->width()) isGrp[gi] = 1u;
    keel::Array<keel::usize> cols(alloc);
    for (keel::usize j = 0u; j < p->width(); ++j) {
        if (isGrp[j]) continue;
        if (!numericOnly || p->cols[j].isNumeric() || p->cols[j].isLogical())
            cols.push_back(j);
    }
    return cols;
}

struct TableGroups {
    keel::Array<keel::Array<keel::usize>> members;
    keel::Array<Value> groupKeyCols;
    keel::usize ng = 0u;

    explicit TableGroups(keel::Allocator *alloc) : members(alloc), groupKeyCols(alloc) {}
};

TableGroups buildTableGroups(const TablePayload *p,
                             keel::ArrayRef<keel::usize> groupCols,
                             bool includeEmpty,
                             keel::Allocator *alloc,
                             keel::Allocator *mr)
{
    TableGroups tg(alloc);
    if (includeEmpty && groupCols.size() == 1u && p->cols[groupCols[0]].isLogical()) {
        const Value &col = p->cols[groupCols[0]];
        const keel::u8 *ld = col.logicalSpan().data();
        keel::Array<keel::usize> fRows(alloc), tRows(alloc);
        for (keel::usize r = 0u; r < p->nrows; ++r) {
            if (ld && r < col.numel() && ld[r] != 0u) tRows.push_back(r);
            else fRows.push_back(r);
        }
        tg.members.push_back(keel::move(fRows));
        tg.members.push_back(keel::move(tRows));
        Value lc = Value::matrix(2u, 1u, ValueType::LOGICAL, mr);
        lc.logicalSpanMut().data()[0] = 0u;
        lc.logicalSpanMut().data()[1] = 1u;
        tg.groupKeyCols.push_back(keel::move(lc));
        tg.ng = 2u;
        return tg;
    }

    keel::Array<keel::usize> ord(alloc);
    ord.resize(p->nrows);
    keel::iota(ord.begin(), ord.end(), keel::usize{0});
    keel::stable_sort(ord.begin(), ord.end(), [&](keel::usize a, keel::usize b) {
        for (keel::usize gc : groupCols) {
            const keel::i32 cmp = compareColumnRows(p->cols[gc], a, b);
            if (cmp != 0) return cmp < 0;
        }
        return false;
    });

    keel::Array<keel::usize> repRows(alloc);
    for (keel::usize idx : ord) {
        bool same = !repRows.empty();
        if (same) {
            for (keel::usize gc : groupCols) {
                if (compareColumnRows(p->cols[gc], repRows.back(), idx) != 0) {
                    same = false;
                    break;
                }
            }
        }
        if (same) {
            tg.members.back().push_back(idx);
        } else {
            repRows.push_back(idx);
            keel::Array<keel::usize> g(alloc);
            g.push_back(idx);
            tg.members.push_back(keel::move(g));
        }
    }
    tg.ng = repRows.size();
    for (keel::usize gc : groupCols)
        tg.groupKeyCols.push_back(sliceColumnRows(p->cols[gc], repRows.as_ref(), mr));
    return tg;
}

bool isValidSummaryMethod(keel::StringRef m)
{
    return m.is_one_of_ignore_ascii_case(
        {"sum", "mean", "median", "mode", "std", "var", "min", "max",
         "range", "nnz", "nummissing", "numnonzero", "all", "any"});
}

keel::f64 computeSummaryScalar(keel::StringRef m, keel::ArrayRef<keel::f64> vals, keel::usize totalGroupRows, keel::Allocator *alloc)
{
    if (m.equals_ignore_ascii_case("sum")) {
        keel::f64 s = 0.0;
        for (keel::f64 v : vals) s += v;
        return s;
    }
    if (m.is_one_of_ignore_ascii_case({"nnz", "numnonzero"})) {
        keel::f64 c = 0.0;
        for (keel::f64 v : vals) if (v != 0.0) c += 1.0;
        return c;
    }
    if (m.equals_ignore_ascii_case("nummissing"))
        return keel::as<keel::f64>(totalGroupRows - vals.size());
    if (m.equals_ignore_ascii_case("all"))
        return keel::all_of(vals, [](keel::f64 v) noexcept { return v != 0.0; }) ? 1.0 : 0.0;
    if (m.equals_ignore_ascii_case("any"))
        return keel::any_of(vals, [](keel::f64 v) noexcept { return v != 0.0; }) ? 1.0 : 0.0;
    if (vals.empty()) return keel::kNaN;
    if (m.equals_ignore_ascii_case("mean")) {
        keel::f64 s = 0.0;
        for (keel::f64 v : vals) s += v;
        return s / keel::as<keel::f64>(vals.size());
    }
    if (m.equals_ignore_ascii_case("min")) return *keel::min_element(vals.begin(), vals.end());
    if (m.equals_ignore_ascii_case("max")) return *keel::max_element(vals.begin(), vals.end());
    if (m.equals_ignore_ascii_case("range"))
        return *keel::max_element(vals.begin(), vals.end()) - *keel::min_element(vals.begin(), vals.end());
    if (m.equals_ignore_ascii_case("median")) {
        keel::Array<keel::f64> tmp(vals.size(), alloc);
        keel::copy_n(vals.data(), vals.size(), tmp.data());
        keel::sort(tmp.begin(), tmp.end());
        const keel::usize n = tmp.size();
        return (n % 2u == 1u) ? tmp[n / 2u] : 0.5 * (tmp[n / 2u - 1u] + tmp[n / 2u]);
    }
    if (m.is_one_of_ignore_ascii_case({"std", "var"})) {
        keel::f64 s = 0.0;
        for (keel::f64 v : vals) s += v;
        const keel::f64 mu = s / keel::as<keel::f64>(vals.size());
        keel::f64 ss = 0.0;
        for (keel::f64 v : vals) ss += (v - mu) * (v - mu);
        const keel::f64 vst = (vals.size() > 1u) ? ss / keel::as<keel::f64>(vals.size() - 1u) : 0.0;
        return m.equals_ignore_ascii_case("std") ? keel::sqrt(vst) : vst;
    }
    if (m.equals_ignore_ascii_case("mode")) {
        keel::Array<keel::f64> tmp(vals.size(), alloc);
        keel::copy_n(vals.data(), vals.size(), tmp.data());
        keel::sort(tmp.begin(), tmp.end());
        keel::f64 bestVal = tmp[0];
        keel::usize bestCnt = 1u, curCnt = 1u;
        for (keel::usize i = 1u; i < tmp.size(); ++i) {
            curCnt = (tmp[i] == tmp[i - 1u]) ? (curCnt + 1u) : 1u;
            if (curCnt > bestCnt) { bestCnt = curCnt; bestVal = tmp[i]; }
        }
        return bestVal;
    }
    return keel::kNaN;
}

bool isValidTransformMethod(keel::StringRef m)
{
    return m.is_one_of_ignore_ascii_case(
        {"zscore", "norm", "meancenter", "rescale", "meanfill", "linearfill", "none"});
}

void transformGroupSlice(keel::StringRef m, keel::ArrayRef<keel::usize> rows,
                         keel::ArrayRef<keel::f64> src, keel::f64 *dst, keel::Allocator *alloc)
{
    if (m.equals_ignore_ascii_case("none")) {
        for (keel::usize r : rows) dst[r] = src[r];
        return;
    }
    keel::Array<keel::f64> finite(alloc);
    keel::f64 sum = 0.0, sqSum = 0.0;
    for (keel::usize r : rows) {
        const keel::f64 v = src[r];
        if (!keel::is_nan(v)) {
            finite.push_back(v);
            sum += v;
            sqSum += v * v;
        }
    }
    const keel::usize nFin = finite.size();
    const keel::f64 mu = (nFin > 0u) ? (sum / keel::as<keel::f64>(nFin)) : keel::kNaN;

    if (m.equals_ignore_ascii_case("meanfill")) {
        for (keel::usize r : rows) dst[r] = keel::is_nan(src[r]) ? mu : src[r];
        return;
    }
    if (m.equals_ignore_ascii_case("meancenter")) {
        for (keel::usize r : rows) dst[r] = keel::is_nan(src[r]) ? src[r] : (src[r] - mu);
        return;
    }
    if (m.equals_ignore_ascii_case("norm")) {
        const keel::f64 denom = keel::sqrt(sqSum);
        for (keel::usize r : rows) dst[r] = (denom == 0.0) ? src[r] : (src[r] / denom);
        return;
    }
    if (m.equals_ignore_ascii_case("zscore")) {
        keel::f64 ss = 0.0;
        for (keel::f64 v : finite) ss += (v - mu) * (v - mu);
        const keel::f64 sd = (nFin > 1u) ? keel::sqrt(ss / keel::as<keel::f64>(nFin - 1u)) : 0.0;
        for (keel::usize r : rows)
            dst[r] = keel::is_nan(src[r]) ? src[r] : ((sd == 0.0) ? 0.0 : (src[r] - mu) / sd);
        return;
    }
    if (m.equals_ignore_ascii_case("rescale")) {
        if (nFin == 0u) { for (keel::usize r : rows) dst[r] = src[r]; return; }
        const keel::f64 lo = *keel::min_element(finite.begin(), finite.end());
        const keel::f64 hi = *keel::max_element(finite.begin(), finite.end());
        const keel::f64 span = hi - lo;
        for (keel::usize r : rows)
            dst[r] = keel::is_nan(src[r]) ? src[r] : ((span == 0.0) ? 0.5 : (src[r] - lo) / span);
        return;
    }
    // linearfill: copy finite values, linearly interpolate internal NaNs
    for (keel::usize r : rows) dst[r] = src[r];
    if (nFin < 2u) return;
    keel::Optional<keel::usize> prevPos;
    for (keel::usize i = 0u; i < rows.size(); ++i) {
        if (keel::is_nan(dst[rows[i]])) continue;
        if (prevPos && *prevPos + 1u < i) {
            const keel::f64 v0 = dst[rows[*prevPos]];
            const keel::f64 v1 = dst[rows[i]];
            const keel::f64 span = keel::as<keel::f64>(i - *prevPos);
            for (keel::usize k = *prevPos + 1u; k < i; ++k) {
                const keel::f64 t = keel::as<keel::f64>(k - *prevPos) / span;
                dst[rows[k]] = v0 + t * (v1 - v0);
            }
        }
        prevPos = i;
    }
}

void methodAllunique(Value &self, keel::ArrayRef<Value> args, keel::usize,
                     keel::MutArrayRef<Value> out, CallContext &ctx)
{
    if (args.size() > 1u)
        argcheck::checkNargin(1u + args.size(), 1u, 2u, "allunique");
    if (args.size() == 1u && (!isSingleText(args[0]) || !args[0].toString().equals_ignore_ascii_case("rows")))
        throw Error("allunique: optional second argument for table must be 'rows'",
                    0, 0, "allunique", "", "numkit:allunique:badFlag");
    keel::Allocator *mr = ctxAlloc(ctx.engine);
    const TablePayload *p = tableCst(self);
    const keel::usize uniq = countTableUniqueRows(p, effAlloc(mr));
    out[0] = Value::logicalScalar(uniq == (p ? p->nrows : 0u), mr);
}

void methodNumunique(Value &self, keel::ArrayRef<Value> args, keel::usize,
                     keel::MutArrayRef<Value> out, CallContext &ctx)
{
    if (args.size() > 1u)
        argcheck::checkNargin(1u + args.size(), 1u, 2u, "numunique");
    if (args.size() == 1u && (!isSingleText(args[0]) || !args[0].toString().equals_ignore_ascii_case("rows")))
        throw Error("numunique: optional second argument for table must be 'rows'",
                    0, 0, "numunique", "", "numkit:numunique:badFlag");
    keel::Allocator *mr = ctxAlloc(ctx.engine);
    const TablePayload *p = tableCst(self);
    out[0] = Value::scalar(keel::as<keel::f64>(countTableUniqueRows(p, effAlloc(mr))), mr);
}

void methodStandardizeMissing(Value &self, keel::ArrayRef<Value> args, keel::usize,
                              keel::MutArrayRef<Value> out, CallContext &ctx)
{
    if (args.empty())
        throw Error("standardizeMissing: not enough input arguments",
                    0, 0, "standardizeMissing", "", "numkit:standardizeMissing:minrhs");
    const TablePayload *p = tableCst(self);
    keel::Allocator *mr = ctxAlloc(ctx.engine);
    keel::Allocator *alloc = effAlloc(mr);

    Value dataVarsVal;
    if (args.size() > 1u) {
        argcheck::ArgParser(args.slice(1u), "standardizeMissing", 3u)
            .unknownTag("badParam")
            .parse(argcheck::optValue(dataVarsVal, "DataVariables"));
    }
    keel::Array<keel::usize> dataCols(alloc);
    if (!dataVarsVal.isUnset()) {
        dataCols = resolveTableSubscript(dataVarsVal, p->width(), p->varNames, true, "standardizeMissing");
    } else {
        for (keel::usize j = 0u; j < p->width(); ++j) dataCols.push_back(j);
    }

    const Value &ind = args[0];
    auto res = p->cloneTable(alloc);
    if (ind.isCell()) {
        keel::Array<keel::f64> numVals(alloc);
        keel::Array<keel::String> strVals(alloc);
        for (keel::usize i = 0u; i < ind.numel(); ++i) {
            const Value &elem = numkit::cells::at(ind, i);
            if (elem.isNumeric() || elem.isLogical()) {
                keel::ArenaTemp sc = keel::get_scratch(alloc);
                for (keel::f64 v : numkit::coerce::viewDouble(elem, sc)) numVals.push_back(v);
            } else if (elem.isText()) {
                if (elem.isString()) {
                    for (keel::usize k = 0u; k < elem.numel(); ++k)
                        if (!numkit::strings::isMissing(elem, k)) strVals.push_back(numkit::strings::elem(elem, k).clone(alloc));
                } else {
                    strVals.push_back(elem.toString().clone(alloc));
                }
            }
        }
        Value numInd, strInd;
        if (!numVals.empty()) numInd = fromRow(numVals.as_ref(), mr);
        if (!strVals.empty()) {
            strInd = numkit::strings::array(1u, strVals.size(), mr);
            for (keel::usize k = 0u; k < strVals.size(); ++k) numkit::strings::elemSet(strInd, k, strVals[k].as_ref());
        }
        for (keel::usize c : dataCols) {
            Value &col = res->cols[c];
            if ((col.isString() || col.isCell()) && !strInd.isUnset())
                col = standardizeMissing(col, strInd, mr);
            else if ((col.isNumeric() || col.isLogical()) && !numInd.isUnset())
                col = standardizeMissing(col, numInd, mr);
        }
    } else {
        for (keel::usize c : dataCols) {
            Value &col = res->cols[c];
            if ((col.isString() || col.isCell()) && ind.isText())
                col = standardizeMissing(col, ind, mr);
            else if ((col.isNumeric() || col.isLogical()) && (ind.isNumeric() || ind.isLogical()))
                col = standardizeMissing(col, ind, mr);
        }
    }
    out[0] = makeTableValue(keel::move(res), mr);
}

void methodGroupcounts(Value &self, keel::ArrayRef<Value> args, keel::usize,
                       keel::MutArrayRef<Value> out, CallContext &ctx)
{
    if (args.empty())
        throw Error("groupcounts: requires groupvars argument",
                    0, 0, "groupcounts", "", "numkit:groupcounts:minrhs");
    const TablePayload *p = tableCst(self);
    keel::Allocator *mr = ctxAlloc(ctx.engine);
    keel::Allocator *alloc = effAlloc(mr);
    auto groupCols = resolveTableSubscript(args[0], p->width(), p->varNames, true, "groupcounts");
    bool includeEmpty = false;
    if (args.size() > 1u) {
        argcheck::ArgParser(args.slice(1u), "groupcounts", 3u)
            .unknownTag("badParam")
            .parse(argcheck::optBool(includeEmpty, "IncludeEmptyGroups"));
    }

    TableGroups tg = buildTableGroups(p, groupCols.as_ref(), includeEmpty, alloc, mr);
    auto res = keel::make_arc_in<TablePayload>(alloc, alloc);
    res->nrows = tg.ng;
    for (keel::usize k = 0u; k < groupCols.size(); ++k) {
        res->varNames.push_back(p->varNames[groupCols[k]].clone(alloc));
        res->cols.push_back(keel::move(tg.groupKeyCols[k]));
    }
    Value gcCol = Value::matrix(tg.ng, 1u, ValueType::DOUBLE, mr);
    Value pctCol = Value::matrix(tg.ng, 1u, ValueType::DOUBLE, mr);
    const keel::f64 pctScale = (p->nrows > 0u) ? (100.0 / keel::as<keel::f64>(p->nrows)) : 0.0;
    for (keel::usize g = 0u; g < tg.ng; ++g) {
        const keel::f64 cnt = keel::as<keel::f64>(tg.members[g].size());
        gcCol.dataMut<keel::f64>()[g] = cnt;
        pctCol.dataMut<keel::f64>()[g] = cnt * pctScale;
    }
    res->varNames.push_back(keel::String::from("GroupCount", alloc));
    res->cols.push_back(keel::move(gcCol));
    res->varNames.push_back(keel::String::from("Percent", alloc));
    res->cols.push_back(keel::move(pctCol));
    out[0] = makeTableValue(keel::move(res), mr);
}

void methodGroupsummary(Value &self, keel::ArrayRef<Value> args, keel::usize,
                        keel::MutArrayRef<Value> out, CallContext &ctx)
{
    if (args.empty())
        throw Error("groupsummary: requires at least groupvars argument",
                    0, 0, "groupsummary", "", "numkit:groupsummary:minrhs");
    const TablePayload *p = tableCst(self);
    keel::Allocator *mr = ctxAlloc(ctx.engine);
    keel::Allocator *alloc = effAlloc(mr);
    auto groupCols = resolveTableSubscript(args[0], p->width(), p->varNames, true, "groupsummary");

    keel::usize nvStart = args.size();
    for (keel::usize k = 1u; k < args.size(); ++k) {
        if (isNvKeyEq(args[k], "IncludeEmptyGroups")) { nvStart = k; break; }
    }
    bool includeEmpty = false;
    if (nvStart < args.size()) {
        argcheck::ArgParser(args.slice(nvStart), "groupsummary", 3u)
            .unknownTag("badParam")
            .parse(argcheck::optBool(includeEmpty, "IncludeEmptyGroups"));
    }

    Value handleMethod;
    keel::Array<keel::String> methods(alloc);
    if (nvStart >= 2u) {
        if (args[1].isFuncHandle()) {
            handleMethod = args[1];
        } else if (isSingleText(args[1])) {
            methods.push_back(keel::String::from(args[1].toString().as_ref(), alloc));
        } else if (args[1].isCell() || args[1].isString()) {
            methods = TablePayload::extractNames(args[1], "groupsummary", "method", alloc);
        } else {
            throw Error("groupsummary: method must be a method name, cellstr, or function handle",
                        0, 0, "groupsummary", "", "numkit:groupsummary:invalidMethod");
        }
        for (const keel::String &m : methods) {
            if (!isValidSummaryMethod(m.as_ref()))
                throw Error(keel::format("groupsummary: unrecognized method '{}'", m.as_ref()),
                            0, 0, "groupsummary", "", "numkit:groupsummary:invalidMethod");
        }
    }
    if (!handleMethod.isFuncHandle() && methods.empty())
        methods.push_back(keel::String::from("mean", alloc));

    keel::Array<keel::usize> dataCols = (nvStart >= 3u)
        ? resolveTableSubscript(args[2], p->width(), p->varNames, true, "groupsummary")
        : defaultNonGroupNumericCols(p, groupCols.as_ref(), true, alloc);

    TableGroups tg = buildTableGroups(p, groupCols.as_ref(), includeEmpty, alloc, mr);
    auto res = keel::make_arc_in<TablePayload>(alloc, alloc);
    res->nrows = tg.ng;
    for (keel::usize k = 0u; k < groupCols.size(); ++k) {
        res->varNames.push_back(p->varNames[groupCols[k]].clone(alloc));
        res->cols.push_back(keel::move(tg.groupKeyCols[k]));
    }
    Value gcCol = Value::matrix(tg.ng, 1u, ValueType::DOUBLE, mr);
    for (keel::usize g = 0u; g < tg.ng; ++g) gcCol.dataMut<keel::f64>()[g] = keel::as<keel::f64>(tg.members[g].size());
    res->varNames.push_back(keel::String::from("GroupCount", alloc));
    res->cols.push_back(keel::move(gcCol));

    if (handleMethod.isFuncHandle()) {
        PluginContext::requireFuncHandle(handleMethod, ctx.engine, "groupsummary", mr);
        for (keel::usize dc : dataCols) {
            Value statCol = Value::matrix(tg.ng, 1u, ValueType::DOUBLE, mr);
            for (keel::usize g = 0u; g < tg.ng; ++g) {
                Value sub = sliceColumnRows(p->cols[dc], tg.members[g].as_ref(), mr);
                Value r = ctx.engine->callFunctionHandle(handleMethod, keel::ArrayRef<Value>(&sub, 1u));
                statCol.dataMut<keel::f64>()[g] = r.toScalar();
            }
            res->varNames.push_back(keel::format_alloc(alloc, "fun_{}", p->varNames[dc]));
            res->cols.push_back(keel::move(statCol));
        }
    } else {
        for (const keel::String &m : methods) {
            for (keel::usize dc : dataCols) {
                const Value &col = p->cols[dc];
                keel::ArenaTemp scratch = keel::get_scratch(mr);
                const bool isNum = col.isNumeric() || col.isLogical();
                const auto cv = isNum ? numkit::coerce::viewDouble(col, scratch) : keel::ArrayRef<keel::f64>{};
                Value statCol = Value::matrix(tg.ng, 1u, ValueType::DOUBLE, mr);
                for (keel::usize g = 0u; g < tg.ng; ++g) {
                    const auto &rows = tg.members[g];
                    keel::Array<keel::f64> vals(alloc);
                    for (keel::usize r : rows)
                        if (isNum && r < cv.size() && !keel::is_nan(cv[r])) vals.push_back(cv[r]);
                    statCol.dataMut<keel::f64>()[g] = computeSummaryScalar(m.as_ref(), vals.as_ref(), rows.size(), alloc);
                }
                res->varNames.push_back(keel::format_alloc(alloc, "{}_{}", m, p->varNames[dc]));
                res->cols.push_back(keel::move(statCol));
            }
        }
    }
    out[0] = makeTableValue(keel::move(res), mr);
}

void methodGroupfilter(Value &self, keel::ArrayRef<Value> args, keel::usize,
                       keel::MutArrayRef<Value> out, CallContext &ctx)
{
    if (args.size() < 2u)
        throw Error("groupfilter: requires groupvars and method arguments",
                    0, 0, "groupfilter", "", "numkit:groupfilter:minrhs");
    if (!args[1].isFuncHandle())
        throw Error("groupfilter: predicate must be a function handle",
                    0, 0, "groupfilter", "", "numkit:groupfilter:badMethod");
    const TablePayload *p = tableCst(self);
    keel::Allocator *mr = ctxAlloc(ctx.engine);
    keel::Allocator *alloc = effAlloc(mr);
    PluginContext::requireFuncHandle(args[1], ctx.engine, "groupfilter", mr);
    auto groupCols = resolveTableSubscript(args[0], p->width(), p->varNames, true, "groupfilter");
    keel::Array<keel::usize> dataCols = (args.size() >= 3u)
        ? resolveTableSubscript(args[2], p->width(), p->varNames, true, "groupfilter")
        : defaultNonGroupNumericCols(p, groupCols.as_ref(), false, alloc);

    TableGroups tg = buildTableGroups(p, groupCols.as_ref(), false, alloc, mr);
    keel::Array<keel::usize> keptRows(alloc);
    keel::Array<Value> callArgs(alloc);
    for (keel::usize g = 0u; g < tg.ng; ++g) {
        const auto &rows = tg.members[g];
        callArgs.clear();
        for (keel::usize dc : dataCols)
            callArgs.push_back(sliceColumnRows(p->cols[dc], rows.as_ref(), mr));
        Value r = ctx.engine->callFunctionHandle(args[1], callArgs.as_ref());
        if (!r.isLogical())
            throw Error("groupfilter: predicate must return a logical scalar or vector",
                        0, 0, "groupfilter", "", "numkit:groupfilter:nonLogical");
        if (r.isScalar()) {
            if (r.toBool()) keptRows.append(rows.as_ref());
        } else if (r.numel() == rows.size()) {
            const keel::u8 *ld = r.logicalSpan().data();
            for (keel::usize j = 0u; j < rows.size(); ++j)
                if (ld[j] != 0u) keptRows.push_back(rows[j]);
        } else {
            throw Error("groupfilter: predicate output size does not match group height",
                        0, 0, "groupfilter", "", "numkit:groupfilter:predicateSize");
        }
    }
    keel::sort(keptRows.begin(), keptRows.end());
    out[0] = makeTableValue(sliceTableRows(p, keptRows.as_ref(), mr), mr);
}

void methodGrouptransform(Value &self, keel::ArrayRef<Value> args, keel::usize,
                          keel::MutArrayRef<Value> out, CallContext &ctx)
{
    if (args.size() < 2u)
        throw Error("grouptransform: requires groupvars and method arguments",
                    0, 0, "grouptransform", "", "numkit:grouptransform:minrhs");
    const TablePayload *p = tableCst(self);
    keel::Allocator *mr = ctxAlloc(ctx.engine);
    keel::Allocator *alloc = effAlloc(mr);
    auto groupCols = resolveTableSubscript(args[0], p->width(), p->varNames, true, "grouptransform");

    keel::usize nvStart = args.size();
    for (keel::usize k = 2u; k < args.size(); ++k) {
        if (isNvKeyEq(args[k], "ReplaceValues")) { nvStart = k; break; }
    }
    bool replaceValues = true;
    if (nvStart < args.size()) {
        argcheck::ArgParser(args.slice(nvStart), "grouptransform", 3u)
            .unknownTag("badParam")
            .parse(argcheck::optBool(replaceValues, "ReplaceValues"));
    }

    const Value &mArg = args[1];
    keel::String methodName(alloc);
    if (mArg.isFuncHandle()) {
        PluginContext::requireFuncHandle(mArg, ctx.engine, "grouptransform", mr);
        methodName = keel::String::from("fun", alloc);
    } else if (isSingleText(mArg)) {
        methodName = keel::String::from(mArg.toString().as_ref(), alloc);
        if (!isValidTransformMethod(methodName.as_ref()))
            throw Error(keel::format("grouptransform: unrecognized method '{}'", methodName.as_ref()),
                        0, 0, "grouptransform", "", "numkit:grouptransform:badMethod");
    } else {
        throw Error("grouptransform: method must be a method name or function handle",
                    0, 0, "grouptransform", "", "numkit:grouptransform:badMethod");
    }

    keel::Array<keel::usize> dataCols = (nvStart >= 3u)
        ? resolveTableSubscript(args[2], p->width(), p->varNames, true, "grouptransform")
        : defaultNonGroupNumericCols(p, groupCols.as_ref(), true, alloc);

    TableGroups tg = buildTableGroups(p, groupCols.as_ref(), false, alloc, mr);
    auto res = p->cloneTable(alloc);
    for (keel::usize dc : dataCols) {
        Value outCol = Value::matrix(p->nrows, 1u, ValueType::DOUBLE, mr);
        keel::f64 *dst = outCol.dataMut<keel::f64>();
        if (mArg.isFuncHandle()) {
            for (keel::usize g = 0u; g < tg.ng; ++g) {
                const auto &rows = tg.members[g];
                Value sub = sliceColumnRows(p->cols[dc], rows.as_ref(), mr);
                Value r = ctx.engine->callFunctionHandle(mArg, keel::ArrayRef<Value>(&sub, 1u));
                if (r.numel() == rows.size()) {
                    keel::ArenaTemp sc = keel::get_scratch(mr);
                    const auto rv = numkit::coerce::viewDouble(r, sc);
                    for (keel::usize j = 0u; j < rows.size(); ++j) dst[rows[j]] = rv[j];
                } else if (r.isScalar()) {
                    const keel::f64 v = r.toScalar();
                    for (keel::usize rIdx : rows) dst[rIdx] = v;
                } else {
                    throw Error("grouptransform: function handle must return scalar or group-length vector",
                                0, 0, "grouptransform", "", "numkit:grouptransform:handleSize");
                }
            }
        } else {
            keel::ArenaTemp sc = keel::get_scratch(mr);
            const auto src = numkit::coerce::viewDouble(p->cols[dc], sc);
            for (keel::usize g = 0u; g < tg.ng; ++g)
                transformGroupSlice(methodName.as_ref(), tg.members[g].as_ref(), src, dst, alloc);
        }
        if (replaceValues) {
            res->cols[dc] = keel::move(outCol);
        } else {
            res->varNames.push_back(keel::format_alloc(alloc, "{}_{}", methodName, p->varNames[dc]));
            res->cols.push_back(keel::move(outCol));
        }
    }
    out[0] = makeTableValue(keel::move(res), mr);
}

} // namespace

void attachTableGroupMethods(BuiltinClass &cls)
{
    cls.methods.put(keel::String::from("allunique"), &methodAllunique);
    cls.methods.put(keel::String::from("numunique"), &methodNumunique);
    cls.methods.put(keel::String::from("standardizeMissing"), &methodStandardizeMissing);
    cls.methods.put(keel::String::from("groupcounts"), &methodGroupcounts);
    cls.methods.put(keel::String::from("groupsummary"), &methodGroupsummary);
    cls.methods.put(keel::String::from("groupfilter"), &methodGroupfilter);
    cls.methods.put(keel::String::from("grouptransform"), &methodGrouptransform);
}

} // namespace numkit::table::detail
