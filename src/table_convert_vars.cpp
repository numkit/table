// src/table_convert_vars.cpp
//
// Predicates, conversions (array/cell/struct/categorical), and variable
// manipulation (addvars/removevars/renamevars/movevars/splitvars/mergevars).
#include "table_internal.hpp"

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/format.h>
#include <keel/function_ref.h>
#include <keel/math.h>
#include <keel/memory.h>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>

namespace numkit::table {

namespace {

const TablePayload *requireTable(const Value &v, const char *fn)
{
    const TablePayload *p = detail::tableCst(v);
    if (!p)
        throw Error(keel::format("{}: first argument must be a table", fn),
                    0, 0, fn, "", keel::format("numkit:{}:notATable", fn));
    return p;
}

Value packUniformColumn(keel::FunctionRef<const Value &(keel::usize)> getter,
                        keel::usize nr,
                        keel::Allocator *mr)
{
    bool allDouble = nr > 0u, allLogical = nr > 0u, allString = nr > 0u;
    for (keel::usize i = 0u; i < nr; ++i) {
        const Value &el = getter(i);
        allDouble &= (el.isNumeric() && !el.isLogical() && el.isScalar() && !el.isComplex());
        allLogical &= (el.isLogical() && el.isScalar());
        allString &= (el.isString() && el.numel() == 1u);
    }
    if (allDouble) {
        Value col = Value::matrix(nr, 1u, ValueType::DOUBLE, mr);
        for (keel::usize i = 0u; i < nr; ++i) col.doubleDataMut()[i] = getter(i).toScalar();
        return col;
    }
    if (allLogical) {
        Value col = Value::matrix(nr, 1u, ValueType::LOGICAL, mr);
        for (keel::usize i = 0u; i < nr; ++i) col.logicalDataMut()[i] = getter(i).toBool() ? 1u : 0u;
        return col;
    }
    if (allString) {
        Value col = Value::stringArray(nr, 1u, mr);
        for (keel::usize i = 0u; i < nr; ++i) col.stringElemSet(i, getter(i).stringElem(0u));
        return col;
    }
    Value col = Value::cell(nr, 1u, mr);
    for (keel::usize i = 0u; i < nr; ++i) col.cellAt(i) = getter(i);
    return col;
}

void applyTableMetaOpts(TablePayload *p,
                        keel::ArrayRef<Value> opts,
                        keel::usize nr,
                        keel::usize nc,
                        const char *fn,
                        keel::Allocator *alloc)
{
    for (keel::usize i = 0u; i + 1u < opts.size(); i += 2u) {
        keel::String key = opts[i].toString();
        const Value &val = opts[i + 1u];
        if (key.equals_ignore_ascii_case("VariableNames")) {
            auto vn = TablePayload::extractNames(val, fn, "VariableNames", alloc);
            TablePayload::validateUniqueNames(vn, nc, fn, "VariableNames");
            p->varNames = keel::move(vn);
        } else if (key.equals_ignore_ascii_case("RowNames")) {
            auto rn = TablePayload::extractNames(val, fn, "RowNames", alloc);
            TablePayload::validateUniqueNames(rn, nr, fn, "RowNames");
            p->rowNames = keel::move(rn);
        } else if (key.equals_ignore_ascii_case("DimensionNames")) {
            auto dn = TablePayload::extractNames(val, fn, "DimensionNames", alloc);
            TablePayload::validateUniqueNames(dn, 2u, fn, "DimensionNames");
            p->dimNames = keel::move(dn);
        } else {
            throw Error(keel::format("{}: unrecognized parameter '{}'", fn, key),
                        0, 0, fn, "", keel::format("numkit:{}:unknownOption", fn));
        }
    }
}

} // namespace

Value istable(const Value &x, keel::Allocator *mr)
{
    const TablePayload *p = detail::tableCst(x);
    return Value::logicalScalar(p != nullptr && !p->isTimetable, mr);
}

Value istimetable(const Value &x, keel::Allocator *mr)
{
    const TablePayload *p = detail::tableCst(x);
    const bool ok = (p != nullptr && p->isTimetable)
                 || (x.isObject() && x.objectClassNameRef() == "timetable");
    return Value::logicalScalar(ok, mr);
}

Value istabular(const Value &x, keel::Allocator *mr)
{
    const bool ok = detail::tableCst(x) != nullptr
                 || (x.isObject() && x.objectClassNameRef() == "timetable");
    return Value::logicalScalar(ok, mr);
}

Value height(const Value &t, keel::Allocator *mr)
{
    if (const TablePayload *p = detail::tableCst(t))
        return Value::scalar(keel::as<keel::f64>(p->nrows), mr);
    return Value::scalar(keel::as<keel::f64>(t.dims().rows()), mr);
}

Value width(const Value &t, keel::Allocator *mr)
{
    if (const TablePayload *p = detail::tableCst(t))
        return Value::scalar(keel::as<keel::f64>(p->width()), mr);
    return Value::scalar(keel::as<keel::f64>(t.dims().cols()), mr);
}

Value table2array(const Value &t, keel::Allocator *mr)
{
    const TablePayload *p = requireTable(t, "table2array");
    keel::Allocator *alloc = detail::effAlloc(mr);
    keel::Array<keel::usize> rIdx(alloc), cIdx(alloc);
    rIdx.resize(p->nrows);
    cIdx.resize(p->width());
    keel::iota(rIdx.begin(), rIdx.end(), keel::usize{0});
    keel::iota(cIdx.begin(), cIdx.end(), keel::usize{0});
    return detail::extractBraceArray(p, rIdx.as_ref(), cIdx.as_ref(), mr);
}

Value array2table(const Value &a, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    if (opts.size() > 6u)
        argcheck::checkNargin(1u + opts.size(), 1u, 7u, "array2table");
    if (a.dims().ndim() > 2u)
        throw Error("array2table: input array must be 2-D",
                    0, 0, "array2table", "", "numkit:array2table:not2D");
    keel::Allocator *alloc = detail::effAlloc(mr);
    const keel::usize nr = a.dims().rows(), nc = a.dims().cols();
    auto p = keel::make_arc_in<TablePayload>(alloc, alloc);
    p->nrows = nr;
    keel::Array<keel::usize> rIdx(alloc);
    rIdx.resize(nr);
    keel::iota(rIdx.begin(), rIdx.end(), keel::usize{0});
    for (keel::usize j = 0u; j < nc; ++j) {
        p->cols.push_back(a.indexGet2D(rIdx.data(), nr, &j, 1u, mr));
        p->varNames.push_back(keel::format_alloc(alloc, "Var{}", j + 1u));
    }
    applyTableMetaOpts(p.get(), opts, nr, nc, "array2table", alloc);
    return makeTableValue(keel::move(p), mr);
}

Value cell2table(const Value &c, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    if (opts.size() > 6u)
        argcheck::checkNargin(1u + opts.size(), 1u, 7u, "cell2table");
    if (!c.isCell() || c.dims().ndim() > 2u)
        throw Error("cell2table: first argument must be a 2-D cell array",
                    0, 0, "cell2table", "", "numkit:cell2table:notACell");
    keel::Allocator *alloc = detail::effAlloc(mr);
    const keel::usize nr = c.dims().rows(), nc = c.dims().cols();
    auto p = keel::make_arc_in<TablePayload>(alloc, alloc);
    p->nrows = nr;
    for (keel::usize j = 0u; j < nc; ++j) {
        auto getter = [&](keel::usize i) -> const Value & { return c.cellAt(i + j * nr); };
        p->cols.push_back(packUniformColumn(getter, nr, mr));
        p->varNames.push_back(keel::format_alloc(alloc, "Var{}", j + 1u));
    }
    applyTableMetaOpts(p.get(), opts, nr, nc, "cell2table", alloc);
    return makeTableValue(keel::move(p), mr);
}

Value table2cell(const Value &t, keel::Allocator *mr)
{
    const TablePayload *p = requireTable(t, "table2cell");
    Value out = Value::cell(p->nrows, p->width(), mr);
    for (keel::usize j = 0u; j < p->width(); ++j) {
        const Value &col = p->cols[j];
        for (keel::usize i = 0u; i < p->nrows; ++i) {
            if (col.isCell() && col.dims().cols() == 1u)
                out.cellAt(i + j * p->nrows) = col.cellAt(i);
            else
                out.cellAt(i + j * p->nrows) = detail::sliceColumnRows(col, keel::ArrayRef<keel::usize>(&i, 1u), mr);
        }
    }
    return out;
}

Value struct2table(const Value &s, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    if (opts.size() > 4u)
        argcheck::checkNargin(1u + opts.size(), 1u, 5u, "struct2table");
    if (!s.isStruct())
        throw Error("struct2table: first argument must be a struct",
                    0, 0, "struct2table", "", "numkit:struct2table:notAStruct");
    keel::Allocator *alloc = detail::effAlloc(mr);
    bool asArray = false;
    keel::Array<keel::String> rnames(alloc);
    for (keel::usize i = 0u; i + 1u < opts.size(); i += 2u) {
        keel::String key = opts[i].toString();
        const Value &val = opts[i + 1u];
        if (key.equals_ignore_ascii_case("AsArray"))
            asArray = val.toBool();
        else if (key.equals_ignore_ascii_case("RowNames"))
            rnames = TablePayload::extractNames(val, "struct2table", "RowNames", alloc);
        else
            throw Error(keel::format("struct2table: unrecognized parameter '{}'", key),
                        0, 0, "struct2table", "", "numkit:struct2table:unknownOption");
    }
    auto fnames = s.fieldNamesInOrder();
    auto p = keel::make_arc_in<TablePayload>(alloc, alloc);
    p->varNames.reserve(fnames.size());
    for (keel::usize j = 0u; j < fnames.size(); ++j)
        p->varNames.push_back(keel::String::from(fnames[j].as_ref(), alloc));
    if (!s.isStructArray() && !asArray) {
        for (keel::usize j = 0u; j < fnames.size(); ++j) {
            const Value &fv = s.field(fnames[j]);
            const keel::usize r = fv.dims().rows();
            if (j == 0u)
                p->nrows = r;
            else if (r != p->nrows)
                throw Error("struct2table: scalar struct fields must have the same number of rows",
                            0, 0, "struct2table", "", "numkit:struct2table:rowCountMismatch");
            p->cols.push_back(fv);
        }
    } else {
        const keel::usize nr = s.isStructArray() ? s.numel() : 1u;
        p->nrows = nr;
        for (keel::usize j = 0u; j < fnames.size(); ++j) {
            const keel::String &fn = fnames[j];
            auto getter = [&](keel::usize i) -> const Value & {
                if (s.isStructArray()) {
                    const Value *found = s.structArrayElem(i).get(fn);
                    return found ? *found : Value::Empty;
                }
                return s.field(fn);
            };
            p->cols.push_back(packUniformColumn(getter, nr, mr));
        }
    }
    if (!rnames.empty()) {
        TablePayload::validateUniqueNames(rnames, p->nrows, "struct2table", "RowNames");
        p->rowNames = keel::move(rnames);
    }
    return makeTableValue(keel::move(p), mr);
}

Value table2struct(const Value &t, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    if (opts.size() > 2u)
        argcheck::checkNargin(1u + opts.size(), 1u, 3u, "table2struct");
    const TablePayload *p = requireTable(t, "table2struct");
    bool toScalar = false;
    for (keel::usize i = 0u; i + 1u < opts.size(); i += 2u) {
        keel::String key = opts[i].toString();
        if (key.equals_ignore_ascii_case("ToScalar"))
            toScalar = opts[i + 1u].toBool();
        else
            throw Error(keel::format("table2struct: unrecognized parameter '{}'", key),
                        0, 0, "table2struct", "", "numkit:table2struct:unknownOption");
    }
    if (toScalar) {
        Value s = Value::structure(mr);
        for (keel::usize j = 0u; j < p->width(); ++j)
            s.field(p->varNames[j]) = p->cols[j];
        return s;
    }
    if (p->nrows == 1u) {
        Value s = Value::structure(mr);
        const keel::usize r0 = 0u;
        for (keel::usize j = 0u; j < p->width(); ++j) {
            const Value &col = p->cols[j];
            s.field(p->varNames[j]) = (col.isCell() && col.dims().cols() == 1u)
                ? col.cellAt(0u)
                : detail::sliceColumnRows(col, keel::ArrayRef<keel::usize>(&r0, 1u), mr);
        }
        return s;
    }
    Value sa = Value::structArray(p->nrows, 1u, mr);
    for (keel::usize j = 0u; j < p->width(); ++j)
        sa.setFieldAll(p->varNames[j], Value::Empty);
    for (keel::usize i = 0u; i < p->nrows; ++i) {
        for (keel::usize j = 0u; j < p->width(); ++j) {
            const Value &col = p->cols[j];
            sa.setField(i, p->varNames[j], (col.isCell() && col.dims().cols() == 1u)
                ? col.cellAt(i)
                : detail::sliceColumnRows(col, keel::ArrayRef<keel::usize>(&i, 1u), mr));
        }
    }
    return sa;
}

Value addvars(const Value &t, const Value &var1, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    const TablePayload *p = requireTable(t, "addvars");
    keel::Allocator *alloc = detail::effAlloc(mr);
    auto out = p->cloneTable(alloc);

    keel::Array<Value> allVars(alloc);
    allVars.reserve(1u + opts.size());
    allVars.push_back(var1);
    for (const auto &v : opts)
        allVars.push_back(v);

    keel::usize dataEnd = allVars.size();
    keel::usize insertPos = out->width();
    keel::Array<keel::String> newNames(alloc);
    while (dataEnd >= 2u && allVars[dataEnd - 2u].isText()) {
        keel::String key = allVars[dataEnd - 2u].toString();
        const Value &val = allVars[dataEnd - 1u];
        if (key.equals_ignore_ascii_case("NewVariableNames")) {
            newNames = TablePayload::extractNames(val, "addvars", "NewVariableNames", alloc);
            dataEnd -= 2u;
        } else if (key.equals_ignore_ascii_case("Before")) {
            auto idx = detail::resolveTableSubscript(val, out->width(), out->varNames, true, "addvars");
            if (!idx.empty()) insertPos = idx[0];
            dataEnd -= 2u;
        } else if (key.equals_ignore_ascii_case("After")) {
            auto idx = detail::resolveTableSubscript(val, out->width(), out->varNames, true, "addvars");
            if (!idx.empty()) insertPos = idx[0] + 1u;
            dataEnd -= 2u;
        } else {
            break;
        }
    }

    for (keel::usize k = 0u; k < dataEnd; ++k) {
        const Value &col = allVars[k];
        if (out->width() == 0u && out->nrows == 0u)
            out->nrows = col.dims().rows();
        else if (col.dims().rows() != out->nrows)
            throw Error("addvars: new variable must match table height",
                        0, 0, "addvars", "", "numkit:addvars:rowCountMismatch");
        keel::String nm(alloc);
        if (k < newNames.size()) {
            nm = newNames[k].clone(alloc);
        } else {
            keel::usize num = out->width() + 1u;
            while (out->findVar(keel::format("Var{}", num)) >= 0)
                ++num;
            nm = keel::format_alloc(alloc, "Var{}", num);
        }
        if (out->findVar(nm) >= 0)
            throw Error(keel::format("addvars: duplicate variable name '{}'", nm),
                        0, 0, "addvars", "", "numkit:addvars:duplicateName");
        const keel::usize pos = keel::min(insertPos + k, out->varNames.size());
        out->varNames.push_back(keel::move(nm));
        for (keel::usize idx = out->varNames.size() - 1u; idx > pos; --idx)
            keel::swap(out->varNames[idx], out->varNames[idx - 1u]);
        out->cols.push_back(col);
        for (keel::usize idx = out->cols.size() - 1u; idx > pos; --idx)
            keel::swap(out->cols[idx], out->cols[idx - 1u]);
    }
    return makeTableValue(keel::move(out), mr);
}

Value removevars(const Value &t, const Value &vars, keel::Allocator *mr)
{
    const TablePayload *p = requireTable(t, "removevars");
    auto dropIdx = detail::resolveTableSubscript(vars, p->width(), p->varNames, true, "removevars");
    keel::Allocator *alloc = detail::effAlloc(mr);
    keel::Array<keel::u8> drop(alloc);
    drop.assign(p->width(), 0u);
    for (keel::usize ci : dropIdx)
        if (ci < p->width()) drop[ci] = 1u;
    auto out = p->cloneTable(alloc);
    out->varNames.clear();
    out->cols.clear();
    for (keel::usize j = 0u; j < p->width(); ++j) {
        if (!drop[j]) {
            out->varNames.push_back(p->varNames[j].clone(alloc));
            out->cols.push_back(p->cols[j]);
        }
    }
    if (out->cols.empty() && out->rowNames.empty())
        out->nrows = 0u;
    return makeTableValue(keel::move(out), mr);
}

Value renamevars(const Value &t, const Value &vars, const Value &newNamesVal, keel::Allocator *mr)
{
    const TablePayload *p = requireTable(t, "renamevars");
    keel::Allocator *alloc = detail::effAlloc(mr);
    auto targetIdx = detail::resolveTableSubscript(vars, p->width(), p->varNames, true, "renamevars");
    auto newNames = TablePayload::extractNames(newNamesVal, "renamevars", "newNames", alloc);
    if (newNames.size() != targetIdx.size())
        throw Error("renamevars: number of new names must match number of specified variables",
                    0, 0, "renamevars", "", "numkit:renamevars:countMismatch");
    auto out = p->cloneTable(alloc);
    for (keel::usize k = 0u; k < targetIdx.size(); ++k)
        out->varNames[targetIdx[k]] = keel::move(newNames[k]);
    TablePayload::validateUniqueNames(out->varNames, out->width(), "renamevars", "VariableNames");
    return makeTableValue(keel::move(out), mr);
}

Value movevars(const Value &t, const Value &vars, const Value &location, const Value &anchorVal, keel::Allocator *mr)
{
    const TablePayload *p = requireTable(t, "movevars");
    keel::Allocator *alloc = detail::effAlloc(mr);
    auto moveIdx = detail::resolveTableSubscript(vars, p->width(), p->varNames, true, "movevars");
    keel::String where = location.toString();
    const bool after = where.equals_ignore_ascii_case("After");
    if (!after && !where.equals_ignore_ascii_case("Before"))
        throw Error("movevars: third argument must be 'Before' or 'After'",
                    0, 0, "movevars", "", "numkit:movevars:invalidLocation");
    auto locIdx = detail::resolveTableSubscript(anchorVal, p->width(), p->varNames, true, "movevars");
    if (locIdx.size() != 1u)
        throw Error("movevars: location must identify a single variable",
                    0, 0, "movevars", "", "numkit:movevars:invalidLocation");
    const keel::usize anchor = locIdx[0];

    keel::Array<keel::u8> moving(alloc);
    moving.assign(p->width(), 0u);
    for (keel::usize mi : moveIdx) moving[mi] = 1u;

    keel::Array<keel::usize> newOrder(alloc);
    for (keel::usize j = 0u; j < p->width(); ++j) {
        if (j == anchor && !after)
            for (keel::usize mi : moveIdx) newOrder.push_back(mi);
        if (!moving[j]) newOrder.push_back(j);
        if (j == anchor && after)
            for (keel::usize mi : moveIdx) newOrder.push_back(mi);
    }
    auto out = p->cloneTable(alloc);
    out->varNames.clear();
    out->cols.clear();
    for (keel::usize j : newOrder) {
        out->varNames.push_back(p->varNames[j].clone(alloc));
        out->cols.push_back(p->cols[j]);
    }
    return makeTableValue(keel::move(out), mr);
}

Value categorical(const Value &a, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    if (opts.size() > 4u)
        argcheck::checkNargin(1u + opts.size(), 1u, 5u, "categorical");
    const keel::usize nr = a.dims().rows(), nc = a.dims().cols();
    Value out = Value::stringArray(nr, nc, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (opts.size() >= 2u) {
        const Value &vset = opts[0];
        auto cnames = TablePayload::extractNames(opts[1], "categorical", "catnames");
        const keel::usize nset = keel::min(vset.numel(), cnames.size());
        const bool isNum = (a.isNumeric() || a.isLogical());
        const auto aView = isNum ? a.viewDouble(scratch) : keel::ArrayRef<keel::f64>{};
        const auto vsetView = (isNum && a.numel() > 0u && nset > 0u) ? vset.viewDouble(scratch) : keel::ArrayRef<keel::f64>{};
        auto vnames = isNum ? keel::Array<keel::String>{} : TablePayload::extractNames(vset, "categorical", "valueset");
        for (keel::usize i = 0u; i < a.numel(); ++i) {
            keel::String mapped;
            if (isNum) {
                const keel::f64 av = aView[i];
                for (keel::usize k = 0u; k < nset; ++k) {
                    if (vsetView[k] == av) { mapped = cnames[k].clone(); break; }
                }
            } else {
                const keel::String as = a.isString() ? a.stringElem(i) : (a.isCell() ? a.cellAt(i).toString() : a.toString());
                for (keel::usize k = 0u; k < keel::min(vnames.size(), cnames.size()); ++k) {
                    if (vnames[k] == as) { mapped = cnames[k].clone(); break; }
                }
            }
            out.stringElemSet(i, mapped);
        }
    } else {
        const auto aView = a.isNumeric() ? a.viewDouble(scratch) : keel::ArrayRef<keel::f64>{};
        for (keel::usize i = 0u; i < a.numel(); ++i) {
            if (a.isString()) out.stringElemSet(i, a.stringElem(i));
            else if (a.isCell()) out.stringElemSet(i, a.cellAt(i).toString());
            else if (a.isLogical()) out.stringElemSet(i, a.logicalData()[i] ? "true" : "false");
            else if (a.isNumeric()) out.stringElemSet(i, keel::format("%g", aView[i]));
        }
    }
    return out;
}

} // namespace numkit::table
