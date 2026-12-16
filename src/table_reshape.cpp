// src/table_reshape.cpp
//
// Table reshaping operations: splitvars, mergevars, stack, and unstack.
#include "table_internal.hpp"

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/subscripts.hpp>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/string_ops.hpp>

namespace numkit::table {

namespace {

const TablePayload *requireReshapeTable(const Value &v, keel::StringRef fn)
{
    const TablePayload *p = detail::tableCst(v);
    if (!p)
        throw Error(keel::format("{}: first argument must be a table", fn),
                    0, 0, fn, "", keel::format("numkit:{}:notATable", fn));
    return p;
}

Value gatherColumnFromRows(const Value &col, keel::ArrayRef<keel::usize> srcRows, keel::Allocator *mr)
{
    return detail::sliceColumnRows(col, srcRows, mr);
}

Value makeStackedDataColumn(const TablePayload *p,
                            keel::ArrayRef<keel::usize> stackCols,
                            keel::Allocator *mr)
{
    const keel::usize nr = p->nrows;
    const keel::usize ns = stackCols.size();
    const keel::usize totR = nr * ns;
    bool allNum = true, allStr = true, allLog = true;
    for (keel::usize ci : stackCols) {
        const Value &c = p->cols[ci];
        allNum &= (c.isNumeric() || c.isLogical());
        allStr &= c.isString();
        allLog &= c.isLogical();
    }
    if (allLog) {
        Value out = Value::matrix(totR, 1u, ValueType::LOGICAL, mr);
        keel::u8 *dst = out.logicalSpanMut().data();
        for (keel::usize r = 0u; r < nr; ++r)
            for (keel::usize k = 0u; k < ns; ++k)
                dst[r * ns + k] = p->cols[stackCols[k]].logicalSpan().data()[r];
        return out;
    }
    if (allNum) {
        Value out = Value::matrix(totR, 1u, ValueType::DOUBLE, mr);
        keel::f64 *dst = out.dataMut<keel::f64>();
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        for (keel::usize k = 0u; k < ns; ++k) {
            const auto cv = coerce::viewDouble(p->cols[stackCols[k]], scratch);
            for (keel::usize r = 0u; r < nr; ++r)
                dst[r * ns + k] = cv[r];
        }
        return out;
    }
    if (allStr) {
        Value out = strings::array(totR, 1u, mr);
        for (keel::usize r = 0u; r < nr; ++r)
            for (keel::usize k = 0u; k < ns; ++k)
                strings::elemSet(out, r * ns + k, strings::elem(p->cols[stackCols[k]], r));
        return out;
    }
    Value out = cells::create(totR, 1u, mr);
    for (keel::usize r = 0u; r < nr; ++r) {
        for (keel::usize k = 0u; k < ns; ++k) {
            const Value &col = p->cols[stackCols[k]];
            cells::atMut(out, r * ns + k) = (col.isCell() && col.dims().cols() == 1u)
                ? cells::at(col, r)
                : detail::sliceColumnRows(col, keel::ArrayRef<keel::usize>(&r, 1u), mr);
        }
    }
    return out;
}

} // namespace

Value splitvars(const Value &t, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    const TablePayload *p = requireReshapeTable(t, "splitvars");
    keel::Allocator *alloc = detail::effAlloc(mr);
    keel::Array<keel::usize> targetCols(alloc);
    keel::Array<keel::String> explicitNames(alloc);
    keel::usize optStart = 0u;
    if (!opts.empty() && !(opts[0].isText() && opts[0].toString().equals_ignore_ascii_case("NewVariableNames"))) {
        targetCols = detail::resolveTableSubscript(opts[0], p->width(), p->varNames, true, "splitvars");
        optStart = 1u;
    } else {
        targetCols.resize(p->width());
        keel::iota(targetCols.begin(), targetCols.end(), keel::usize{0});
    }
    if (optStart < opts.size()) {
        argcheck::ArgParser(opts.slice(optStart), "splitvars", 2u + optStart)
            .unknownTag("unknownOption")
            .parse(argcheck::optCustom("NewVariableNames", [&](const Value &val) {
                explicitNames = TablePayload::extractNames(val, "splitvars", "NewVariableNames", alloc);
            }));
    }
    keel::Array<keel::u8> isTarget(alloc);
    isTarget.assign(p->width(), 0u);
    for (keel::usize ci : targetCols)
        if (ci < p->width()) isTarget[ci] = 1u;

    keel::usize expectedSplitCols = 0u;
    for (keel::usize j = 0u; j < p->width(); ++j) {
        const keel::usize nc = p->cols[j].dims().cols();
        if (isTarget[j] && nc > 1u) expectedSplitCols += nc;
    }
    if (!explicitNames.empty() && explicitNames.size() != expectedSplitCols)
        throw Error("splitvars: NewVariableNames length must match number of split variables",
                    0, 0, "splitvars", "", "numkit:splitvars:invalidNewVariableNames");

    auto out = p->cloneTable(alloc);
    out->varNames.clear();
    out->cols.clear();
    out->varUnits.clear();
    out->varDescriptions.clear();
    keel::Array<keel::usize> allR(alloc);
    allR.resize(p->nrows);
    keel::iota(allR.begin(), allR.end(), keel::usize{0});
    keel::usize expIdx = 0u;
    for (keel::usize j = 0u; j < p->width(); ++j) {
        const Value &col = p->cols[j];
        const keel::usize nc = col.dims().cols();
        if (!isTarget[j] || nc <= 1u) {
            out->varNames.push_back(p->varNames[j].clone(alloc));
            out->cols.push_back(col);
        } else {
            for (keel::usize c = 0u; c < nc; ++c) {
                keel::String nm = (expIdx < explicitNames.size())
                    ? explicitNames[expIdx++].clone(alloc)
                    : keel::format_alloc(alloc, "{}_{}", p->varNames[j], c + 1u);
                out->varNames.push_back(keel::move(nm));
                out->cols.push_back(indexGet2D(col, allR.data(), p->nrows, &c, 1u, mr));
            }
        }
    }
    TablePayload::validateUniqueNames(out->varNames, out->width(), "splitvars", "VariableNames");
    return makeTableValue(keel::move(out), mr);
}

Value mergevars(const Value &t, const Value &vars, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    const TablePayload *p = requireReshapeTable(t, "mergevars");
    keel::Allocator *alloc = detail::effAlloc(mr);
    auto mIdx = detail::resolveTableSubscript(vars, p->width(), p->varNames, true, "mergevars");
    if (mIdx.empty())
        return makeTableValue(p->cloneTable(alloc), mr);
    keel::String newName(alloc);
    bool mergeAsCell = false;
    argcheck::ArgParser(opts, "mergevars", 3u)
        .unknownTag("unknownOption")
        .parse(
            argcheck::optString(newName, "NewVariableName"),
            argcheck::optBool(mergeAsCell, "MergeAsCell"));
    if (newName.empty())
        newName = p->varNames[mIdx[0]].clone(alloc);

    keel::Array<keel::usize> allR(alloc);
    allR.resize(p->nrows);
    keel::iota(allR.begin(), allR.end(), keel::usize{0});
    Value merged;
    if (mergeAsCell) {
        merged = cells::create(p->nrows, mIdx.size(), mr);
        for (keel::usize k = 0u; k < mIdx.size(); ++k) {
            const Value &col = p->cols[mIdx[k]];
            for (keel::usize r = 0u; r < p->nrows; ++r) {
                cells::atMut(merged, r + k * p->nrows) = (col.isCell() && col.dims().cols() == 1u)
                    ? cells::at(col, r)
                    : detail::sliceColumnRows(col, keel::ArrayRef<keel::usize>(&r, 1u), mr);
            }
        }
    } else {
        merged = detail::extractBraceArray(p, allR.as_ref(), mIdx.as_ref(), mr);
    }

    keel::Array<keel::u8> isMerged(alloc);
    isMerged.assign(p->width(), 0u);
    for (keel::usize mi : mIdx) isMerged[mi] = 1u;
    const keel::usize firstPos = mIdx[0];

    auto out = p->cloneTable(alloc);
    out->varNames.clear();
    out->cols.clear();
    out->varUnits.clear();
    out->varDescriptions.clear();
    for (keel::usize j = 0u; j < p->width(); ++j) {
        if (j == firstPos) {
            out->varNames.push_back(keel::move(newName));
            out->cols.push_back(keel::move(merged));
        } else if (!isMerged[j]) {
            out->varNames.push_back(p->varNames[j].clone(alloc));
            out->cols.push_back(p->cols[j]);
        }
    }
    TablePayload::validateUniqueNames(out->varNames, out->width(), "mergevars", "VariableNames");
    return makeTableValue(keel::move(out), mr);
}

void stack(const Value &t, const Value &vars, keel::ArrayRef<Value> opts,
           keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const TablePayload *p = requireReshapeTable(t, "stack");
    keel::Allocator *alloc = detail::effAlloc(mr);
    auto stackCols = detail::resolveTableSubscript(vars, p->width(), p->varNames, true, "stack");

    keel::String dataVarName(alloc), indVarName(alloc);
    keel::Array<keel::usize> constCols(alloc);
    bool hasConstCols = false;
    argcheck::ArgParser(opts, "stack", 3u)
        .unknownTag("unknownOption")
        .parse(
            argcheck::optString(dataVarName, "NewDataVariableName"),
            argcheck::optString(indVarName, "IndexVariableName"),
            argcheck::optCustom("ConstantVariables", [&](const Value &val) {
                constCols = detail::resolveTableSubscript(val, p->width(), p->varNames, true, "stack");
                hasConstCols = true;
            }));
    if (!hasConstCols) {
        keel::Array<keel::u8> isStacked(alloc);
        isStacked.assign(p->width(), 0u);
        for (keel::usize ci : stackCols) isStacked[ci] = 1u;
        for (keel::usize j = 0u; j < p->width(); ++j)
            if (!isStacked[j]) constCols.push_back(j);
    }
    if (dataVarName.empty())
        dataVarName = keel::String::from("Data", alloc);
    if (indVarName.empty())
        indVarName = keel::format_alloc(alloc, "{}_Indicator", dataVarName);

    const keel::usize nr = p->nrows;
    const keel::usize ns = stackCols.size();
    const keel::usize totR = nr * ns;
    keel::Array<keel::usize> srcRows(alloc);
    srcRows.reserve(totR);
    Value indCol = strings::array(totR, 1u, mr);
    for (keel::usize r = 0u; r < nr; ++r) {
        for (keel::usize k = 0u; k < ns; ++k) {
            srcRows.push_back(r);
            strings::elemSet(indCol, r * ns + k, p->varNames[stackCols[k]].as_ref());
        }
    }

    auto out = keel::make_arc_in<TablePayload>(alloc, alloc);
    out->nrows = totR;
    for (keel::usize cj : constCols) {
        out->varNames.push_back(p->varNames[cj].clone(alloc));
        out->cols.push_back(gatherColumnFromRows(p->cols[cj], srcRows.as_ref(), mr));
    }
    out->varNames.push_back(keel::move(indVarName));
    out->cols.push_back(keel::move(indCol));
    out->varNames.push_back(keel::move(dataVarName));
    out->cols.push_back(makeStackedDataColumn(p, stackCols.as_ref(), mr));

    if (!outs.empty())
        outs[0] = makeTableValue(keel::move(out), mr);
    if (outs.size() >= 2u) {
        Value iu = Value::matrix(totR, 1u, ValueType::DOUBLE, mr);
        for (keel::usize i = 0u; i < totR; ++i)
            iu.dataMut<keel::f64>()[i] = keel::as<keel::f64>(srcRows[i] + 1u);
        outs[1] = keel::move(iu);
    }
}

void unstack(const Value &t, const Value &vars, const Value &ivar,
             keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const TablePayload *p = requireReshapeTable(t, "unstack");
    keel::Allocator *alloc = detail::effAlloc(mr);
    auto dataCols = detail::resolveTableSubscript(vars, p->width(), p->varNames, true, "unstack");
    auto indCols = detail::resolveTableSubscript(ivar, p->width(), p->varNames, true, "unstack");
    if (indCols.size() != 1u || dataCols.empty())
        throw Error("unstack: indicator must resolve to a single variable",
                    0, 0, "unstack", "", "numkit:unstack:invalidIndicator");
    const keel::usize indCol = indCols[0];

    keel::Array<keel::usize> groupCols(alloc);
    bool hasGroupOpt = false;
    argcheck::ArgParser(opts, "unstack", 4u)
        .unknownTag("unknownOption")
        .parse(argcheck::optCustom("GroupingVariables", [&](const Value &val) {
            groupCols = detail::resolveTableSubscript(val, p->width(), p->varNames, true, "unstack");
            hasGroupOpt = true;
        }));
    if (!hasGroupOpt) {
        keel::Array<keel::u8> used(alloc);
        used.assign(p->width(), 0u);
        used[indCol] = 1u;
        for (keel::usize di : dataCols) used[di] = 1u;
        for (keel::usize j = 0u; j < p->width(); ++j)
            if (!used[j]) groupCols.push_back(j);
    }

    auto indText = [&](keel::usize r) -> keel::String {
        const Value &c = p->cols[indCol];
        if (c.isString()) return strings::elem(c, r, alloc);
        if (c.isCell() && cells::at(c, r).isText()) return keel::String::from(cells::at(c, r).toString().as_ref(), alloc);
        return detail::formatTableCell(c, r);
    };

    keel::Array<keel::String> indKeys(alloc);
    keel::Array<keel::usize> rowIndIdx(alloc);
    rowIndIdx.resize(p->nrows);
    for (keel::usize r = 0u; r < p->nrows; ++r) {
        keel::String k = indText(r);
        keel::i32 hit = -1;
        for (keel::usize u = 0u; u < indKeys.size(); ++u) {
            if (indKeys[u] == k) { hit = keel::as<keel::i32>(u); break; }
        }
        if (hit < 0) {
            hit = keel::as<keel::i32>(indKeys.size());
            indKeys.push_back(keel::move(k));
        }
        rowIndIdx[r] = keel::as<keel::usize>(hit);
    }

    keel::Array<keel::usize> repRows(alloc);
    keel::Array<keel::usize> rowGrpIdx(alloc);
    rowGrpIdx.resize(p->nrows);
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
            hit = keel::as<keel::i32>(repRows.size());
            repRows.push_back(r);
        }
        rowGrpIdx[r] = keel::as<keel::usize>(hit);
    }

    const keel::usize ng = repRows.size();
    auto out = keel::make_arc_in<TablePayload>(alloc, alloc);
    out->nrows = ng;
    for (keel::usize gc : groupCols) {
        out->varNames.push_back(p->varNames[gc].clone(alloc));
        out->cols.push_back(detail::sliceColumnRows(p->cols[gc], repRows.as_ref(), mr));
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    for (keel::usize di : dataCols) {
        const Value &src = p->cols[di];
        const auto sv = (src.isNumeric() || src.isLogical()) ? coerce::viewDouble(src, scratch) : keel::ArrayRef<keel::f64>{};
        for (keel::usize ik = 0u; ik < indKeys.size(); ++ik) {
            keel::String colName = dataCols.size() == 1u
                ? indKeys[ik].clone(alloc)
                : keel::format_alloc(alloc, "{}_{}", indKeys[ik], p->varNames[di]);
            out->varNames.push_back(keel::move(colName));
            Value newCol = detail::makeMissingColumnLike(src, ng, mr);
            for (keel::usize r = 0u; r < p->nrows; ++r) {
                if (rowIndIdx[r] != ik) continue;
                const keel::usize gr = rowGrpIdx[r];
                if (newCol.isString() && src.isString()) strings::elemSet(newCol, gr, strings::elem(src, r));
                else if (newCol.isCell()) {
                    cells::atMut(newCol, gr) = src.isCell()
                        ? cells::at(src, r)
                        : detail::sliceColumnRows(src, keel::ArrayRef<keel::usize>(&r, 1u), mr);
                } else if (!sv.empty()) {
                    newCol.dataMut<keel::f64>()[gr] = sv[r];
                }
            }
            out->cols.push_back(keel::move(newCol));
        }
    }
    if (!outs.empty())
        outs[0] = makeTableValue(keel::move(out), mr);
    if (outs.size() >= 2u) {
        Value is = Value::matrix(ng, 1u, ValueType::DOUBLE, mr);
        for (keel::usize g = 0u; g < ng; ++g)
            is.dataMut<keel::f64>()[g] = keel::as<keel::f64>(repRows[g] + 1u);
        outs[1] = keel::move(is);
    }
}

} // namespace numkit::table
