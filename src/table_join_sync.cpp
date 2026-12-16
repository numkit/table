// src/table_join_sync.cpp
//
// Relational table joins (join, innerjoin, outerjoin) and timetable
// resampling/synchronization (retime, synchronize).
#include "table_internal.hpp"

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/subscripts.hpp>
#include <numkit/value/object.hpp>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/string_ops.hpp>

namespace numkit::table {

namespace {

struct JoinKeySpec {
    keel::Array<keel::usize> lKeyCols;
    keel::Array<keel::usize> rKeyCols;
    bool mergeKeys = false;
    keel::String joinType;

    explicit JoinKeySpec(keel::Allocator *alloc)
        : lKeyCols(alloc), rKeyCols(alloc), joinType(keel::String::from("full", alloc)) {}
};

JoinKeySpec parseJoinKeys(const TablePayload *lp, const TablePayload *rp,
                          keel::ArrayRef<Value> opts, keel::StringRef fn, keel::Allocator *alloc)
{
    JoinKeySpec spec(alloc);
    keel::Array<keel::String> leftKeys(alloc), rightKeys(alloc);
    argcheck::ArgParser(opts, fn, 3u)
        .unknownTag("unknownOption")
        .parse(
            argcheck::optCustom("Keys", [&](const Value &val) {
                leftKeys = TablePayload::extractNames(val, fn, "Keys", alloc);
                rightKeys = leftKeys.clone(alloc);
            }),
            argcheck::optCustom("LeftKeys", [&](const Value &val) {
                leftKeys = TablePayload::extractNames(val, fn, "LeftKeys", alloc);
            }),
            argcheck::optCustom("RightKeys", [&](const Value &val) {
                rightKeys = TablePayload::extractNames(val, fn, "RightKeys", alloc);
            }),
            argcheck::optBool(spec.mergeKeys, "MergeKeys"),
            argcheck::optString(spec.joinType, "Type"));
    if (leftKeys.empty()) {
        for (const auto &vn : lp->varNames) {
            if (rp->findVar(vn) >= 0) {
                leftKeys.push_back(vn.clone(alloc));
                rightKeys.push_back(vn.clone(alloc));
            }
        }
    }
    for (const auto &kn : leftKeys) {
        const keel::i32 idx = lp->findVar(kn);
        if (idx < 0)
            throw Error(keel::format("{}: unrecognized key variable '{}'", fn, kn),
                        0, 0, fn, "", keel::format("numkit:{}:unknownKey", fn));
        spec.lKeyCols.push_back(keel::as<keel::usize>(idx));
    }
    for (const auto &kn : rightKeys) {
        const keel::i32 idx = rp->findVar(kn);
        if (idx < 0)
            throw Error(keel::format("{}: unrecognized key variable '{}'", fn, kn),
                        0, 0, fn, "", keel::format("numkit:{}:unknownKey", fn));
        spec.rKeyCols.push_back(keel::as<keel::usize>(idx));
    }
    if (spec.lKeyCols.empty() || spec.rKeyCols.empty() || spec.lKeyCols.size() != spec.rKeyCols.size())
        throw Error(keel::format("{}: tables must share at least one key variable", fn),
                    0, 0, fn, "", keel::format("numkit:{}:noKeyVariables", fn));
    return spec;
}

bool joinRowKeysMatch(const TablePayload *lp, const TablePayload *rp,
                      keel::ArrayRef<keel::usize> lKeyCols, keel::ArrayRef<keel::usize> rKeyCols,
                      keel::ArrayRef<keel::ArrayRef<keel::f64>> lNumViews,
                      keel::ArrayRef<keel::ArrayRef<keel::f64>> rNumViews,
                      keel::usize lr, keel::usize rr)
{
    const keel::usize nKeys = keel::min(lKeyCols.size(), rKeyCols.size());
    for (keel::usize k = 0u; k < nKeys; ++k) {
        const Value &lc = lp->cols[lKeyCols[k]];
        const Value &rc = rp->cols[rKeyCols[k]];
        if (lc.isObject() && rc.isObject()) {
            const auto *s1 = objects::stateAt(lc, lr);
            const auto *s2 = objects::stateAt(rc, rr);
            if (s1 && s1->native && s2 && s2->native) {
                const keel::f64 d1 = s1->native->asDouble();
                const keel::f64 d2 = s2->native->asDouble();
                if (keel::is_nan(d1) || keel::is_nan(d2) || keel::abs(d1 - d2) > 1e-9)
                    return false;
                continue;
            }
        }
        if ((lc.isNumeric() || lc.isLogical()) && (rc.isNumeric() || rc.isLogical())) {
            const keel::f64 d1 = lNumViews[k][lr];
            const keel::f64 d2 = rNumViews[k][rr];
            if (keel::is_nan(d1) || keel::is_nan(d2) || d1 != d2)
                return false;
            continue;
        }
        if (detail::formatTableCell(lc, lr) != detail::formatTableCell(rc, rr))
            return false;
    }
    return true;
}

Value buildIndexVec(keel::ArrayRef<keel::isize> matchIdx, keel::Allocator *mr)
{
    Value v = Value::matrix(matchIdx.size(), 1u, ValueType::DOUBLE, mr);
    for (keel::usize i = 0u; i < matchIdx.size(); ++i)
        v.dataMut<keel::f64>()[i] = matchIdx[i] >= 0 ? keel::as<keel::f64>(matchIdx[i] + 1) : 0.0;
    return v;
}

Value assembleSparseColumn(const Value &srcCol, keel::ArrayRef<keel::isize> rowMap, keel::Allocator *mr)
{
    const keel::usize nr = rowMap.size();
    const keel::usize nc = srcCol.dims().cols();
    bool hasMissing = false;
    keel::Array<keel::usize> validSrc(detail::effAlloc(mr));
    validSrc.reserve(nr);
    for (keel::isize r : rowMap) {
        if (r < 0) hasMissing = true;
        else validSrc.push_back(keel::as<keel::usize>(r));
    }
    if (!hasMissing)
        return detail::sliceColumnRows(srcCol, validSrc.as_ref(), mr);

    Value out = detail::makeMissingColumnLike(srcCol, nr, mr);
    if (srcCol.isString()) {
        const keel::usize srcRows = srcCol.dims().rows();
        for (keel::usize cc = 0u; cc < nc; ++cc) {
            for (keel::usize r = 0u; r < nr; ++r) {
                if (rowMap[r] >= 0) {
                    const keel::usize sr = keel::as<keel::usize>(rowMap[r]);
                    const keel::usize sIdx = sr + cc * srcRows;
                    const keel::usize dIdx = r + cc * nr;
                    if (strings::isMissing(srcCol, sIdx))
                        strings::setMissing(out, dIdx);
                    else
                        strings::elemSet(out, dIdx, strings::elemRef(srcCol, sIdx));
                }
            }
        }
        return out;
    }
    if (srcCol.isCell()) {
        for (keel::usize cc = 0u; cc < nc; ++cc) {
            for (keel::usize r = 0u; r < nr; ++r) {
                if (rowMap[r] >= 0) {
                    const keel::usize sr = keel::as<keel::usize>(rowMap[r]);
                    cells::atMut(out, r + cc * nr) = cells::at(srcCol, sr + cc * srcCol.dims().rows());
                }
            }
        }
        return out;
    }
    if (srcCol.isNumeric() || srcCol.isLogical()) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto sv = coerce::viewDouble(srcCol, scratch);
        keel::f64 *dst = out.dataMut<keel::f64>();
        for (keel::usize cc = 0u; cc < nc; ++cc) {
            for (keel::usize r = 0u; r < nr; ++r) {
                if (rowMap[r] >= 0) {
                    const keel::usize sr = keel::as<keel::usize>(rowMap[r]);
                    dst[r + cc * nr] = sv[sr + cc * srcCol.dims().rows()];
                }
            }
        }
    }
    return out;
}

} // namespace

void innerjoin(const Value &left, const Value &right, keel::ArrayRef<Value> opts,
               keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const TablePayload *lp = detail::tableCst(left);
    const TablePayload *rp = detail::tableCst(right);
    if (!lp || !rp)
        throw Error("innerjoin: first two arguments must be tables",
                    0, 0, "innerjoin", "", "numkit:innerjoin:notATable");
    keel::Allocator *alloc = detail::effAlloc(mr);
    JoinKeySpec spec = parseJoinKeys(lp, rp, opts, "innerjoin", alloc);
    const keel::usize nKeys = keel::min(spec.lKeyCols.size(), spec.rKeyCols.size());

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::ArrayRef<keel::f64>> lNumViews(nKeys, scratch.allocator());
    keel::Array<keel::ArrayRef<keel::f64>> rNumViews(nKeys, scratch.allocator());
    for (keel::usize k = 0u; k < nKeys; ++k) {
        const Value &lc = lp->cols[spec.lKeyCols[k]];
        const Value &rc = rp->cols[spec.rKeyCols[k]];
        if ((lc.isNumeric() || lc.isLogical()) && (rc.isNumeric() || rc.isLogical())) {
            lNumViews[k] = coerce::viewDouble(lc, scratch);
            rNumViews[k] = coerce::viewDouble(rc, scratch);
        }
    }

    keel::Array<keel::usize> lMatch(alloc), rMatch(alloc);
    for (keel::usize lr = 0u; lr < lp->nrows; ++lr) {
        for (keel::usize rr = 0u; rr < rp->nrows; ++rr) {
            if (joinRowKeysMatch(lp, rp, spec.lKeyCols.as_ref(), spec.rKeyCols.as_ref(),
                                 lNumViews.as_ref(), rNumViews.as_ref(), lr, rr)) {
                lMatch.push_back(lr);
                rMatch.push_back(rr);
            }
        }
    }

    auto res = keel::make_arc_in<TablePayload>(alloc, alloc);
    res->nrows = lMatch.size();
    res->isTimetable = lp->isTimetable;
    res->rowTimesName = lp->rowTimesName.clone(alloc);
    if (!lp->rowTimes.isEmpty())
        res->rowTimes = detail::sliceColumnRows(lp->rowTimes, lMatch.as_ref(), mr);
    for (keel::usize j = 0u; j < lp->width(); ++j) {
        res->varNames.push_back(lp->varNames[j].clone(alloc));
        res->cols.push_back(detail::sliceColumnRows(lp->cols[j], lMatch.as_ref(), mr));
    }
    for (keel::usize j = 0u; j < rp->width(); ++j) {
        if (keel::find(spec.rKeyCols.begin(), spec.rKeyCols.end(), j) != spec.rKeyCols.end())
            continue;
        keel::String vn = rp->varNames[j].clone(alloc);
        if (res->findVar(vn) >= 0) vn.append("_right");
        res->varNames.push_back(keel::move(vn));
        res->cols.push_back(detail::sliceColumnRows(rp->cols[j], rMatch.as_ref(), mr));
    }
    if (!outs.empty())
        outs[0] = makeTableValue(keel::move(res), mr);
    if (outs.size() >= 2u) {
        Value ia = Value::matrix(lMatch.size(), 1u, ValueType::DOUBLE, mr);
        for (keel::usize i = 0u; i < lMatch.size(); ++i) ia.dataMut<keel::f64>()[i] = keel::as<keel::f64>(lMatch[i] + 1u);
        outs[1] = keel::move(ia);
    }
    if (outs.size() >= 3u) {
        Value ib = Value::matrix(rMatch.size(), 1u, ValueType::DOUBLE, mr);
        for (keel::usize i = 0u; i < rMatch.size(); ++i) ib.dataMut<keel::f64>()[i] = keel::as<keel::f64>(rMatch[i] + 1u);
        outs[2] = keel::move(ib);
    }
}

void join(const Value &left, const Value &right, keel::ArrayRef<Value> opts,
          keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const TablePayload *lp = detail::tableCst(left);
    const TablePayload *rp = detail::tableCst(right);
    if (!lp || !rp)
        throw Error("join: first two arguments must be tables",
                    0, 0, "join", "", "numkit:join:notATable");
    keel::Allocator *alloc = detail::effAlloc(mr);
    JoinKeySpec spec = parseJoinKeys(lp, rp, opts, "join", alloc);
    const keel::usize nKeys = keel::min(spec.lKeyCols.size(), spec.rKeyCols.size());

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::ArrayRef<keel::f64>> lNumViews(nKeys, scratch.allocator());
    keel::Array<keel::ArrayRef<keel::f64>> rNumViews(nKeys, scratch.allocator());
    for (keel::usize k = 0u; k < nKeys; ++k) {
        const Value &lc = lp->cols[spec.lKeyCols[k]];
        const Value &rc = rp->cols[spec.rKeyCols[k]];
        if ((lc.isNumeric() || lc.isLogical()) && (rc.isNumeric() || rc.isLogical())) {
            lNumViews[k] = coerce::viewDouble(lc, scratch);
            rNumViews[k] = coerce::viewDouble(rc, scratch);
        }
    }

    keel::Array<keel::usize> rMatch(alloc);
    rMatch.reserve(lp->nrows);
    for (keel::usize lr = 0u; lr < lp->nrows; ++lr) {
        keel::i32 hit = -1;
        for (keel::usize rr = 0u; rr < rp->nrows; ++rr) {
            if (joinRowKeysMatch(lp, rp, spec.lKeyCols.as_ref(), spec.rKeyCols.as_ref(),
                                 lNumViews.as_ref(), rNumViews.as_ref(), lr, rr)) {
                hit = keel::as<keel::i32>(rr);
                break;
            }
        }
        if (hit < 0)
            throw Error("join: key value in left table has no match in right table",
                        0, 0, "join", "", "numkit:join:unmatchedKey");
        rMatch.push_back(keel::as<keel::usize>(hit));
    }

    auto res = lp->cloneTable(alloc);
    for (keel::usize j = 0u; j < rp->width(); ++j) {
        if (keel::find(spec.rKeyCols.begin(), spec.rKeyCols.end(), j) != spec.rKeyCols.end())
            continue;
        keel::String vn = rp->varNames[j].clone(alloc);
        if (res->findVar(vn) >= 0) vn.append("_right");
        res->varNames.push_back(keel::move(vn));
        res->cols.push_back(detail::sliceColumnRows(rp->cols[j], rMatch.as_ref(), mr));
    }
    if (!outs.empty())
        outs[0] = makeTableValue(keel::move(res), mr);
    if (outs.size() >= 2u) {
        Value ib = Value::matrix(rMatch.size(), 1u, ValueType::DOUBLE, mr);
        for (keel::usize i = 0u; i < rMatch.size(); ++i) ib.dataMut<keel::f64>()[i] = keel::as<keel::f64>(rMatch[i] + 1u);
        outs[1] = keel::move(ib);
    }
}

namespace {

keel::String resolveOuterjoinArgName(const Value &tbl,
                                     PluginContext *ctx,
                                     Environment *env,
                                     keel::Allocator *alloc)
{
    keel::String found(alloc);
    if (!ctx) return found;
    auto scanEnv = [&](Environment *targetEnv) {
        if (!found.empty()) return;
        ctx->forEachEnvVar(targetEnv, [&](keel::StringRef vname, const Value &vval) {
            if (!found.empty() || vname == "ans") return;
            if (tbl.sharesStorageWith(vval)) found = keel::String::from(vname, alloc);
        });
    };
    if (env) scanEnv(env);
    if (found.empty()) {
        if (Environment *caller = ctx->callerEnv(0u)) scanEnv(caller);
    }
    if (found.empty()) scanEnv(nullptr);
    return found;
}

} // namespace

namespace detail {

void outerjoinCtx(const Value &left, const Value &right, keel::ArrayRef<Value> opts,
                  PluginContext *ctx, Environment *env,
                  keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const TablePayload *lp = detail::tableCst(left);
    const TablePayload *rp = detail::tableCst(right);
    if (!lp || !rp)
        throw Error("outerjoin: first two arguments must be tables",
                    0, 0, "outerjoin", "", "numkit:outerjoin:notATable");
    keel::Allocator *alloc = detail::effAlloc(mr);
    keel::String lName = resolveOuterjoinArgName(left, ctx, env, alloc);
    keel::String rName = resolveOuterjoinArgName(right, ctx, env, alloc);
    const bool useArgNames = !lName.empty() && !rName.empty() && lName != rName;
    const keel::String lSuffix = keel::format_alloc(alloc, "_{}", useArgNames ? lName.as_ref() : keel::StringRef("left"));
    const keel::String rSuffix = keel::format_alloc(alloc, "_{}", useArgNames ? rName.as_ref() : keel::StringRef("right"));

    JoinKeySpec spec = parseJoinKeys(lp, rp, opts, "outerjoin", alloc);
    const bool keepUnmatchedLeft = spec.joinType.is_one_of_ignore_ascii_case({"full", "left"});
    const bool keepUnmatchedRight = spec.joinType.is_one_of_ignore_ascii_case({"full", "right"});
    const keel::usize nKeys = keel::min(spec.lKeyCols.size(), spec.rKeyCols.size());

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::ArrayRef<keel::f64>> lNumViews(nKeys, scratch.allocator());
    keel::Array<keel::ArrayRef<keel::f64>> rNumViews(nKeys, scratch.allocator());
    for (keel::usize k = 0u; k < nKeys; ++k) {
        const Value &lc = lp->cols[spec.lKeyCols[k]];
        const Value &rc = rp->cols[spec.rKeyCols[k]];
        if ((lc.isNumeric() || lc.isLogical()) && (rc.isNumeric() || rc.isLogical())) {
            lNumViews[k] = coerce::viewDouble(lc, scratch);
            rNumViews[k] = coerce::viewDouble(rc, scratch);
        }
    }

    keel::Array<keel::u8> rMatched(alloc);
    rMatched.assign(rp->nrows, 0u);
    keel::Array<keel::isize> lRows(alloc), rRows(alloc);
    for (keel::usize lr = 0u; lr < lp->nrows; ++lr) {
        bool any = false;
        for (keel::usize rr = 0u; rr < rp->nrows; ++rr) {
            if (joinRowKeysMatch(lp, rp, spec.lKeyCols.as_ref(), spec.rKeyCols.as_ref(),
                                 lNumViews.as_ref(), rNumViews.as_ref(), lr, rr)) {
                lRows.push_back(keel::as<keel::isize>(lr));
                rRows.push_back(keel::as<keel::isize>(rr));
                rMatched[rr] = 1u;
                any = true;
            }
        }
        if (!any && keepUnmatchedLeft) {
            lRows.push_back(keel::as<keel::isize>(lr));
            rRows.push_back(-1);
        }
    }
    if (keepUnmatchedRight) {
        for (keel::usize rr = 0u; rr < rp->nrows; ++rr) {
            if (!rMatched[rr]) {
                lRows.push_back(-1);
                rRows.push_back(keel::as<keel::isize>(rr));
            }
        }
    }

    auto res = keel::make_arc_in<TablePayload>(alloc, alloc);
    res->nrows = lRows.size();
    for (keel::usize j = 0u; j < lp->width(); ++j) {
        keel::i32 kIdx = -1;
        for (keel::usize k = 0u; k < nKeys; ++k) {
            if (spec.lKeyCols[k] == j) { kIdx = keel::as<keel::i32>(k); break; }
        }
        keel::String vn = lp->varNames[j].clone(alloc);
        if (kIdx >= 0 && !spec.mergeKeys && rp->findVar(vn) >= 0)
            vn.append(lSuffix.as_ref());
        Value col = assembleSparseColumn(lp->cols[j], lRows.as_ref(), mr);
        if (kIdx >= 0 && spec.mergeKeys) {
            Value rKeyCol = assembleSparseColumn(rp->cols[spec.rKeyCols[keel::as<keel::usize>(kIdx)]], rRows.as_ref(), mr);
            keel::Array<keel::usize> fillIdx(alloc);
            for (keel::usize i = 0u; i < lRows.size(); ++i)
                if (lRows[i] < 0) fillIdx.push_back(i);
            if (!fillIdx.empty()) {
                Value patch = detail::sliceColumnRows(rKeyCol, fillIdx.as_ref(), mr);
                keel::Array<keel::usize> allC(alloc);
                allC.resize(col.dims().cols());
                keel::iota(allC.begin(), allC.end(), keel::usize{0});
                indexSet2D(col, fillIdx.data(), fillIdx.size(), allC.data(), allC.size(), patch);
            }
        }
        res->varNames.push_back(keel::move(vn));
        res->cols.push_back(keel::move(col));
    }
    for (keel::usize j = 0u; j < rp->width(); ++j) {
        const bool isKey = keel::find(spec.rKeyCols.begin(), spec.rKeyCols.end(), j) != spec.rKeyCols.end();
        if (isKey && spec.mergeKeys) continue;
        keel::String vn = rp->varNames[j].clone(alloc);
        if (isKey && lp->findVar(vn) >= 0) vn.append(rSuffix.as_ref());
        else if (res->findVar(vn) >= 0) vn.append(rSuffix.as_ref());
        res->varNames.push_back(keel::move(vn));
        res->cols.push_back(assembleSparseColumn(rp->cols[j], rRows.as_ref(), mr));
    }
    if (!outs.empty()) outs[0] = makeTableValue(keel::move(res), mr);
    if (outs.size() >= 2u) outs[1] = buildIndexVec(lRows.as_ref(), mr);
    if (outs.size() >= 3u) outs[2] = buildIndexVec(rRows.as_ref(), mr);
}

} // namespace detail

void outerjoin(const Value &left, const Value &right, keel::ArrayRef<Value> opts,
               keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    detail::outerjoinCtx(left, right, opts, nullptr, nullptr, outs, mr);
}

} // namespace numkit::table
