// src/table_apply.cpp
//
// Functional application across table variables and rows: varfun and rowfun.
#include "table_internal.hpp"

#include <keel/algo.h>
#include <keel/format.h>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/datatypes.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/fn_handle.hpp>
#include <numkit/value/cell_ops.hpp>

namespace numkit::table {

namespace {

const TablePayload *requireApplyTable(const Value &v, keel::StringRef fn)
{
    const TablePayload *p = detail::tableCst(v);
    if (!p)
        throw Error(keel::format("{}: 2nd argument must be a table", fn),
                    0, 0, fn, "", keel::format("numkit:{}:notATable", fn));
    return p;
}

Value packCellAsFormat(const keel::Array<Value> &elems,
                       keel::StringRef fmt,
                       keel::StringRef colName,
                       keel::Allocator *mr)
{
    keel::Allocator *alloc = detail::effAlloc(mr);
    const keel::usize n = elems.size();
    if (fmt.equals_ignore_ascii_case("cell")) {
        Value c = cells::create(n, 1u, mr);
        for (keel::usize i = 0u; i < n; ++i) cells::atMut(c, i) = elems[i];
        return c;
    }
    if (fmt.equals_ignore_ascii_case("uniform")) {
        bool allScalar = true;
        for (const auto &e : elems)
            allScalar &= (e.isScalar() && (e.isNumeric() || e.isLogical()));
        if (!allScalar)
            throw Error("Output values must be scalars when OutputFormat is 'uniform'",
                        0, 0, "table", "", "numkit:table:nonScalarOutput");
        Value v = Value::matrix(n, 1u, ValueType::DOUBLE, mr);
        for (keel::usize i = 0u; i < n; ++i) v.dataMut<keel::f64>()[i] = elems[i].toScalar();
        return v;
    }
    auto res = keel::make_arc_in<TablePayload>(alloc, alloc);
    res->nrows = n;
    bool allScalar = n > 0u;
    for (const auto &e : elems)
        allScalar &= (e.isScalar() && (e.isNumeric() || e.isLogical()));
    if (allScalar) {
        Value col = Value::matrix(n, 1u, ValueType::DOUBLE, mr);
        for (keel::usize i = 0u; i < n; ++i) col.dataMut<keel::f64>()[i] = elems[i].toScalar();
        res->cols.push_back(keel::move(col));
    } else {
        Value col = cells::create(n, 1u, mr);
        for (keel::usize i = 0u; i < n; ++i) cells::atMut(col, i) = elems[i];
        res->cols.push_back(keel::move(col));
    }
    res->varNames.push_back(keel::String::from(colName, alloc));
    return makeTableValue(keel::move(res), mr);
}

} // namespace

Value varfun(const Value &func, const Value &t, keel::ArrayRef<Value> opts,
             PluginContext *ctx, keel::Allocator *mr)
{
    PluginContext::requireFuncHandle(func, ctx, "varfun", mr);
    const TablePayload *p = requireApplyTable(t, "varfun");
    keel::Allocator *alloc = detail::effAlloc(mr);

    keel::Array<keel::usize> inCols(alloc), groupCols(alloc);
    bool hasIn = false;
    keel::String outFmt = keel::String::from("table", alloc);
    argcheck::ArgParser(opts, "varfun", 3u)
        .unknownTag("unknownOption")
        .parse(
            argcheck::optCustom("InputVariables", [&](const Value &val) {
                inCols = detail::resolveTableSubscript(val, p->width(), p->varNames, true, "varfun");
                hasIn = true;
            }),
            argcheck::optCustom("GroupingVariables", [&](const Value &val) {
                groupCols = detail::resolveTableSubscript(val, p->width(), p->varNames, true, "varfun");
            }),
            argcheck::optString(outFmt, "OutputFormat"));
    if (!hasIn) {
        keel::Array<keel::u8> isGrp(alloc);
        isGrp.assign(p->width(), 0u);
        for (keel::usize gi : groupCols) if (gi < p->width()) isGrp[gi] = 1u;
        for (keel::usize j = 0u; j < p->width(); ++j)
            if (!isGrp[j]) inCols.push_back(j);
    }

    const keel::StringRef rawFnName = fn_handle::nameRef(func);
    const keel::StringRef fnPrefix = (isValidFieldName(rawFnName) && !rawFnName.starts_with("__anon"))
        ? rawFnName
        : keel::StringRef("Fun");

    if (groupCols.empty()) {
        keel::Array<Value> results(alloc);
        results.reserve(inCols.size());
        for (keel::usize ci : inCols) {
            const Value arg = p->cols[ci];
            results.push_back(ctx->callFunctionHandle(func, keel::ArrayRef<Value>(&arg, 1u)));
        }
        if (outFmt.equals_ignore_ascii_case("cell")) {
            Value c = cells::create(1u, results.size(), mr);
            for (keel::usize k = 0u; k < results.size(); ++k) cells::atMut(c, k) = results[k];
            return c;
        }
        if (outFmt.equals_ignore_ascii_case("uniform")) {
            Value v = Value::matrix(1u, results.size(), ValueType::DOUBLE, mr);
            for (keel::usize k = 0u; k < results.size(); ++k) v.dataMut<keel::f64>()[k] = results[k].toScalar();
            return v;
        }
        auto res = keel::make_arc_in<TablePayload>(alloc, alloc);
        res->nrows = results.empty() ? 0u : results[0].dims().rows();
        for (keel::usize k = 0u; k < inCols.size(); ++k) {
            res->varNames.push_back(keel::format_alloc(alloc, "{}_{}", fnPrefix, p->varNames[inCols[k]]));
            res->cols.push_back(results[k]);
        }
        return makeTableValue(keel::move(res), mr);
    }

    keel::Array<keel::usize> repRows(alloc);
    keel::Array<keel::Array<keel::usize>> groups(alloc);
    for (keel::usize r = 0u; r < p->nrows; ++r) {
        keel::i32 hit = -1;
        for (keel::usize g = 0u; g < repRows.size(); ++g) {
            bool same = true;
            for (keel::usize gc : groupCols) {
                if (detail::compareColumnRows(p->cols[gc], repRows[g], r) != 0) { same = false; break; }
            }
            if (same) { hit = keel::as<keel::i32>(g); break; }
        }
        if (hit < 0) {
            repRows.push_back(r);
            keel::Array<keel::usize> g(alloc);
            g.push_back(r);
            groups.push_back(keel::move(g));
        } else {
            groups[keel::as<keel::usize>(hit)].push_back(r);
        }
    }

    const keel::usize ng = repRows.size();
    auto res = keel::make_arc_in<TablePayload>(alloc, alloc);
    res->nrows = ng;
    for (keel::usize gc : groupCols) {
        res->varNames.push_back(p->varNames[gc].clone(alloc));
        res->cols.push_back(detail::sliceColumnRows(p->cols[gc], repRows.as_ref(), mr));
    }
    Value gcCol = Value::matrix(ng, 1u, ValueType::DOUBLE, mr);
    for (keel::usize g = 0u; g < ng; ++g) gcCol.dataMut<keel::f64>()[g] = keel::as<keel::f64>(groups[g].size());
    res->varNames.push_back(keel::String::from("GroupCount", alloc));
    res->cols.push_back(keel::move(gcCol));

    for (keel::usize ci : inCols) {
        keel::Array<Value> gVals(alloc);
        gVals.reserve(ng);
        for (keel::usize g = 0u; g < ng; ++g) {
            Value sub = detail::sliceColumnRows(p->cols[ci], groups[g].as_ref(), mr);
            gVals.push_back(ctx->callFunctionHandle(func, keel::ArrayRef<Value>(&sub, 1u)));
        }
        res->varNames.push_back(keel::format_alloc(alloc, "{}_{}", fnPrefix, p->varNames[ci]));
        Value tmpTbl = packCellAsFormat(gVals, "table", "Tmp", mr);
        res->cols.push_back(detail::tableCst(tmpTbl)->cols[0]);
    }
    return makeTableValue(keel::move(res), mr);
}

Value rowfun(const Value &func, const Value &t, keel::ArrayRef<Value> opts,
             PluginContext *ctx, keel::Allocator *mr)
{
    PluginContext::requireFuncHandle(func, ctx, "rowfun", mr);
    const TablePayload *p = requireApplyTable(t, "rowfun");
    keel::Allocator *alloc = detail::effAlloc(mr);

    keel::Array<keel::usize> inCols(alloc);
    bool hasIn = false;
    keel::String outFmt = keel::String::from("table", alloc);
    keel::String outVarName = keel::String::from("Var1", alloc);
    argcheck::ArgParser(opts, "rowfun", 3u)
        .unknownTag("unknownOption")
        .parse(
            argcheck::optCustom("InputVariables", [&](const Value &val) {
                inCols = detail::resolveTableSubscript(val, p->width(), p->varNames, true, "rowfun");
                hasIn = true;
            }),
            argcheck::optString(outFmt, "OutputFormat"),
            argcheck::optCustom("OutputVariableNames", [&](const Value &val) {
                auto names = TablePayload::extractNames(val, "rowfun", "OutputVariableNames", alloc);
                if (!names.empty()) outVarName = keel::move(names[0]);
            }));
    if (!hasIn) {
        inCols.resize(p->width());
        keel::iota(inCols.begin(), inCols.end(), keel::usize{0});
    }

    keel::Array<Value> results(alloc);
    results.reserve(p->nrows);
    keel::Array<Value> rowArgs(alloc);
    rowArgs.resize(inCols.size());
    for (keel::usize r = 0u; r < p->nrows; ++r) {
        for (keel::usize k = 0u; k < inCols.size(); ++k) {
            const Value &col = p->cols[inCols[k]];
            rowArgs[k] = (col.isCell() && col.dims().cols() == 1u)
                ? cells::at(col, r)
                : detail::sliceColumnRows(col, keel::ArrayRef<keel::usize>(&r, 1u), mr);
        }
        results.push_back(ctx->callFunctionHandle(func, rowArgs.as_ref()));
    }
    return packCellAsFormat(results, outFmt.as_ref(), outVarName.as_ref(), mr);
}

} // namespace numkit::table
