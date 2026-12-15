// src/table_timetable.cpp
//
// Timetable resampling (retime) and multi-timetable alignment (synchronize).
#include "table_internal.hpp"

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/calendar.h>
#include <keel/math.h>

#include <numkit/value/error.hpp>
#include <numkit/value/tensor_ops.hpp>
#include <numkit/value/object.hpp>

namespace numkit::table {

Value retime(const Value &tt, const Value &newTimeBasisVal, const Value &methodVal,
             keel::ArrayRef<Value>, keel::Allocator *mr)
{
    const TablePayload *p = detail::tableCst(tt);
    keel::Allocator *alloc = detail::effAlloc(mr);
    if (!p || p->rowTimes.isEmpty() || !p->rowTimes.isObject())
        return makeTableValue(p ? p->cloneTable(alloc) : keel::make_arc_in<TablePayload>(alloc, alloc), mr);

    const keel::String newTimeBasis = newTimeBasisVal.toString();
    const keel::String method = methodVal.isEmpty() ? keel::String::from("mean", alloc) : methodVal.toString();
    const bool quarterly = newTimeBasis.equals_ignore_ascii_case("quarterly");
    const bool yearly = newTimeBasis.is_one_of_ignore_ascii_case({"yearly", "annual"});
    if (!quarterly && !yearly)
        return makeTableValue(p->cloneTable(alloc), mr);

    auto getYMD = [&](keel::usize r, keel::i32 &y, keel::i32 &m, keel::i32 &q) {
        const auto *st = objects::stateAt(p->rowTimes, r);
        const keel::f64 sd = (st && st->native) ? st->native->asDouble() : 0.0;
        const keel::CivilDateTime dt = keel::decompose_serial_day(sd);
        y = keel::as<keel::i32>(dt.year);
        m = dt.month;
        q = (m - 1) / 3 + 1;
    };
    auto makeQuarterStart = [&](keel::i32 y, keel::i32 q) -> Value {
        const keel::i32 m = (q - 1) * 3 + 1;
        const keel::f64 sd = keel::compose_serial_day(
            keel::as<keel::f64>(y), keel::as<keel::f64>(m), 1.0);
        const auto *origSt = objects::stateAt(p->rowTimes, 0u);
        auto st = keel::make_arc_in<ObjectState>(alloc, alloc);
        if (origSt) {
            for (auto entry : origSt->props)
                st->props.put(keel::String::from(entry.key.as_ref()), entry.value);
            if (origSt->native) {
                st->native = origSt->native->fromScalarDouble(sd, alloc);
                if (!st->native) st->native = origSt->native->clone(alloc);
            }
        }
        return objects::create("datetime", keel::move(st), false, alloc);
    };

    struct Bucket { keel::i32 y; keel::i32 b; keel::Array<keel::usize> rows; };
    keel::Array<Bucket> buckets(alloc);
    for (keel::usize r = 0u; r < p->nrows; ++r) {
        keel::i32 y = 0, m = 0, q = 0;
        getYMD(r, y, m, q);
        const keel::i32 bKey = quarterly ? q : 1;
        if (buckets.empty() || buckets.back().y != y || buckets.back().b != bKey) {
            keel::Array<keel::usize> bRows(alloc);
            bRows.push_back(r);
            buckets.push_back(Bucket{y, bKey, keel::move(bRows)});
        } else {
            buckets.back().rows.push_back(r);
        }
    }

    const keel::usize nb = buckets.size();
    auto res = keel::make_arc_in<TablePayload>(alloc, alloc);
    res->isTimetable = true;
    res->rowTimesName = p->rowTimesName.clone(alloc);
    res->dimNames = p->dimNames.clone(alloc);
    res->varNames = p->varNames.clone(alloc);
    res->nrows = nb;
    keel::Array<Value> rtElems(alloc);
    rtElems.reserve(nb);
    for (keel::usize g = 0u; g < nb; ++g)
        rtElems.push_back(makeQuarterStart(buckets[g].y, quarterly ? buckets[g].b : 1));
    res->rowTimes = vertcat(keel::ArrayRef<Value>(rtElems.data(), rtElems.size()), mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    for (keel::usize j = 0u; j < p->width(); ++j) {
        const Value &col = p->cols[j];
        const auto cv = col.isNumeric() ? coerce::viewDouble(col, scratch) : keel::ArrayRef<keel::f64>{};
        Value outCol = Value::matrix(nb, 1u, ValueType::DOUBLE, mr);
        keel::f64 *dst = outCol.dataMut<keel::f64>();
        for (keel::usize g = 0u; g < nb; ++g) {
            keel::Array<keel::f64> vals(alloc);
            for (keel::usize r : buckets[g].rows) {
                if (col.isNumeric() && r < cv.size() && !keel::is_nan(cv[r]))
                    vals.push_back(cv[r]);
            }
            keel::f64 val = keel::kNaN;
            if (!vals.empty()) {
                if (method.equals_ignore_ascii_case("firstvalue")) val = vals.front();
                else if (method.equals_ignore_ascii_case("lastvalue")) val = vals.back();
                else if (method.equals_ignore_ascii_case("sum")) { val = 0.0; for (keel::f64 v : vals) val += v; }
                else if (method.equals_ignore_ascii_case("min")) val = *keel::min_element(vals.begin(), vals.end());
                else if (method.equals_ignore_ascii_case("max")) val = *keel::max_element(vals.begin(), vals.end());
                else { keel::f64 s = 0.0; for (keel::f64 v : vals) s += v; val = s / keel::as<keel::f64>(vals.size()); }
            }
            dst[g] = val;
        }
        res->cols.push_back(keel::move(outCol));
    }
    return makeTableValue(keel::move(res), mr);
}

Value synchronize(const Value &tt1, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::Allocator *alloc = detail::effAlloc(mr);
    keel::Array<const TablePayload *> tables(alloc);
    if (const TablePayload *tp = detail::tableCst(tt1))
        tables.push_back(tp);
    bool intersectMode = false;
    for (const auto &a : opts) {
        if (const TablePayload *tp = detail::tableCst(a))
            tables.push_back(tp);
        else if (a.isText() && a.toString().equals_ignore_ascii_case("intersection"))
            intersectMode = true;
    }
    if (tables.empty())
        throw Error("synchronize: requires at least one timetable", 0, 0, "synchronize", "", "numkit:synchronize:minrhs");

    auto getSd = [](const Value &rt, keel::usize r) -> keel::f64 {
        const auto *st = objects::stateAt(rt, r);
        return (st && st->native) ? st->native->asDouble() : keel::kNaN;
    };
    keel::Array<keel::f64> allSd(alloc);
    keel::Array<Value> allDt(alloc);
    for (const auto *tp : tables) {
        for (keel::usize r = 0u; r < tp->nrows; ++r) {
            const keel::f64 sd = getSd(tp->rowTimes, r);
            if (keel::is_nan(sd)) continue;
            bool found = false;
            for (keel::f64 m : allSd) {
                if (keel::abs(m - sd) < 1e-6) { found = true; break; }
            }
            if (!found) {
                allSd.push_back(sd);
                allDt.push_back(detail::sliceColumnRows(tp->rowTimes, keel::ArrayRef<keel::usize>(&r, 1u), mr));
            }
        }
    }
    if (intersectMode) {
        keel::Array<keel::f64> filtSd(alloc);
        keel::Array<Value> filtDt(alloc);
        for (keel::usize k = 0u; k < allSd.size(); ++k) {
            const keel::f64 sd = allSd[k];
            bool inAll = true;
            for (const auto *tp : tables) {
                bool inThis = false;
                for (keel::usize r = 0u; r < tp->nrows; ++r) {
                    const keel::f64 tsd = getSd(tp->rowTimes, r);
                    if (!keel::is_nan(tsd) && keel::abs(tsd - sd) < 1e-6) { inThis = true; break; }
                }
                if (!inThis) { inAll = false; break; }
            }
            if (inAll) {
                filtSd.push_back(sd);
                filtDt.push_back(allDt[k]);
            }
        }
        allSd = keel::move(filtSd);
        allDt = keel::move(filtDt);
    }
    keel::Array<keel::usize> ord(alloc);
    ord.resize(allSd.size());
    keel::iota(ord.begin(), ord.end(), keel::usize{0});
    keel::sort(ord.begin(), ord.end(), [&](keel::usize a, keel::usize b) { return allSd[a] < allSd[b]; });

    const keel::usize nr = ord.size();
    auto res = keel::make_arc_in<TablePayload>(alloc, alloc);
    res->isTimetable = true;
    res->rowTimesName = tables[0]->rowTimesName.clone(alloc);
    res->nrows = nr;
    keel::Array<Value> sortedDt(alloc);
    sortedDt.resize(nr);
    keel::Array<keel::f64> sortedSd(alloc);
    sortedSd.resize(nr);
    for (keel::usize i = 0u; i < nr; ++i) {
        sortedDt[i] = allDt[ord[i]];
        sortedSd[i] = allSd[ord[i]];
    }
    res->rowTimes = vertcat(keel::ArrayRef<Value>(sortedDt.data(), sortedDt.size()), mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    for (const auto *tp : tables) {
        keel::Array<keel::i32> rowMap(alloc);
        rowMap.assign(nr, -1);
        for (keel::usize r = 0u; r < tp->nrows; ++r) {
            const keel::f64 sd = getSd(tp->rowTimes, r);
            for (keel::usize i = 0u; i < nr; ++i) {
                if (keel::abs(sortedSd[i] - sd) < 1e-6) { rowMap[i] = keel::as<keel::i32>(r); break; }
            }
        }
        for (keel::usize j = 0u; j < tp->width(); ++j) {
            keel::String vn = tp->varNames[j].clone(alloc);
            if (res->findVar(vn) >= 0) vn.append("_2");
            res->varNames.push_back(keel::move(vn));
            const Value &src = tp->cols[j];
            const auto srcV = src.isNumeric() ? coerce::viewDouble(src, scratch) : keel::ArrayRef<keel::f64>{};
            Value col = Value::matrix(nr, 1u, ValueType::DOUBLE, mr);
            keel::f64 *dst = col.dataMut<keel::f64>();
            for (keel::usize i = 0u; i < nr; ++i)
                dst[i] = (rowMap[i] >= 0 && src.isNumeric()) ? srcV[keel::as<keel::usize>(rowMap[i])] : keel::kNaN;
            res->cols.push_back(keel::move(col));
        }
    }
    return makeTableValue(keel::move(res), mr);
}

} // namespace numkit::table
