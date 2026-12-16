// src/table_ctor.cpp
//
// Shared table helpers, table/timetable construction, and property accessors.
#include "table_internal.hpp"

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/subscripts.hpp>
#include <numkit/value/tensor_ops.hpp>
#include <numkit/value/object.hpp>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/string_ops.hpp>

namespace numkit::table::detail {

bool isSingleText(const Value &v)
{
    return v.isText() && (v.isChar() || v.numel() == 1u);
}

bool isKnownTableOption(const Value &v)
{
    if (!v.isText() || v.dims().rows() > 1u)
        return false;
    if (v.isString() && v.numel() != 1u)
        return false;
    keel::String s = v.toString();
    return s.is_one_of_ignore_ascii_case({
        "VariableNames", "RowNames", "DimensionNames",
        "VariableUnits", "VariableDescriptions"});
}

Value sliceColumnRows(const Value &col,
                      keel::ArrayRef<keel::usize> rIdx,
                      keel::Allocator *mr)
{
    const keel::usize nc = col.dims().cols();
    keel::Array<keel::usize> cIdx(effAlloc(mr));
    cIdx.resize(nc);
    keel::iota(cIdx.begin(), cIdx.end(), keel::usize{0});
    return indexGet2D(col, rIdx.data(), rIdx.size(), cIdx.data(), cIdx.size(), mr);
}

keel::Arc<TablePayload> sliceTableRows(const TablePayload *p,
                                       keel::ArrayRef<keel::usize> rIdx,
                                       keel::Allocator *mr)
{
    keel::Allocator *alloc = effAlloc(mr);
    auto sub = p->cloneTable(alloc);
    sub->nrows = rIdx.size();
    for (keel::usize j = 0u; j < sub->cols.size(); ++j)
        sub->cols[j] = sliceColumnRows(p->cols[j], rIdx, mr);
    if (!sub->rowTimes.isEmpty())
        sub->rowTimes = sliceColumnRows(p->rowTimes, rIdx, mr);
    if (!sub->rowNames.empty()) {
        keel::Array<keel::String> nrn(alloc);
        nrn.reserve(rIdx.size());
        for (keel::usize r : rIdx)
            nrn.push_back(p->rowNames[r].clone(alloc));
        sub->rowNames = keel::move(nrn);
    }
    return sub;
}

keel::Array<keel::usize> resolveTableSubscript(const Value &sub,
                                               keel::usize limit,
                                               const keel::Array<keel::String> &names,
                                               bool isColDim,
                                               keel::StringRef fn)
{
    if (sub.isChar() && sub.toString() == ":") {
        keel::Array<keel::usize> idx;
        idx.resize(limit);
        keel::iota(idx.begin(), idx.end(), keel::usize{0});
        return idx;
    }
    if (sub.isText() || sub.isCell()) {
        auto wanted = TablePayload::extractNames(sub, fn, isColDim ? "VariableNames" : "RowNames");
        keel::Array<keel::usize> idx;
        idx.reserve(wanted.size());
        for (const auto &nm : wanted) {
            keel::i32 found = -1;
            for (keel::usize i = 0u; i < names.size(); ++i) {
                if (names[i] == nm) {
                    found = keel::as<keel::i32>(i);
                    break;
                }
            }
            if (found < 0) {
                throw Error(keel::format("{}: unrecognized {} name '{}'",
                                         fn, (isColDim ? "table variable" : "row"), nm),
                            0, 0, fn, "", keel::format("numkit:{}:unrecognizedName", fn));
            }
            idx.push_back(keel::as<keel::usize>(found));
        }
        return idx;
    }
    return resolveIndices(sub, limit);
}

Value extractBraceArray(const TablePayload *p,
                        keel::ArrayRef<keel::usize> rIdx,
                        keel::ArrayRef<keel::usize> cIdx,
                        keel::Allocator *mr)
{
    if (cIdx.empty())
        return Value::matrix(rIdx.size(), 0u, ValueType::DOUBLE, mr);
    if (cIdx.size() == 1u)
        return sliceColumnRows(p->cols[cIdx[0]], rIdx, mr);

    keel::Array<Value> sliced(effAlloc(mr));
    sliced.reserve(cIdx.size());
    keel::usize totalCols = 0u;
    bool allCell = true, allString = true, allLogical = true, allNumeric = true;
    for (keel::usize ci : cIdx) {
        Value s = sliceColumnRows(p->cols[ci], rIdx, mr);
        totalCols += s.dims().cols();
        allCell &= s.isCell();
        allString &= s.isString();
        allLogical &= s.isLogical();
        allNumeric &= (s.isNumeric() || s.isLogical());
        sliced.push_back(keel::move(s));
    }

    const keel::usize nr = rIdx.size();
    if (allCell) {
        Value out = cells::create(nr, totalCols, mr);
        keel::usize colOff = 0u;
        for (const auto &s : sliced) {
            const keel::usize sc = s.dims().cols();
            for (keel::usize j = 0u; j < sc; ++j)
                for (keel::usize i = 0u; i < nr; ++i)
                    cells::atMut(out, i + (colOff + j) * nr) = cells::at(s, i + j * nr);
            colOff += sc;
        }
        return out;
    }
    if (allString) {
        Value out = strings::array(nr, totalCols, mr);
        keel::usize colOff = 0u;
        for (const auto &s : sliced) {
            const keel::usize sc = s.dims().cols();
            for (keel::usize j = 0u; j < sc; ++j)
                for (keel::usize i = 0u; i < nr; ++i)
                    strings::copySlot(out, i + (colOff + j) * nr, s, i + j * nr);
            colOff += sc;
        }
        return out;
    }
    if (allLogical) {
        Value out = Value::matrix(nr, totalCols, ValueType::LOGICAL, mr);
        keel::u8 *dst = out.logicalSpanMut().data();
        keel::usize colOff = 0u;
        for (const auto &s : sliced) {
            const keel::usize sc = s.dims().cols();
            for (keel::usize j = 0u; j < sc; ++j)
                for (keel::usize i = 0u; i < nr; ++i)
                    dst[i + (colOff + j) * nr] = s.logicalSpan().data()[i + j * nr];
            colOff += sc;
        }
        return out;
    }
    if (allNumeric) {
        Value out = Value::matrix(nr, totalCols, ValueType::DOUBLE, mr);
        keel::f64 *dst = out.dataMut<keel::f64>();
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::usize colOff = 0u;
        for (const auto &s : sliced) {
            const auto sv = coerce::viewDouble(s, scratch);
            const keel::usize sc = s.dims().cols();
            for (keel::usize j = 0u; j < sc; ++j)
                for (keel::usize i = 0u; i < nr; ++i)
                    dst[i + (colOff + j) * nr] = sv[i + j * nr];
            colOff += sc;
        }
        return out;
    }
    throw Error("table: cannot concatenate table variables of incompatible types in '{}' indexing",
                0, 0, "table", "", "numkit:table:incompatibleBraceTypes");
}

Value makeMissingColumnLike(const Value &col, keel::usize nrows, keel::Allocator *mr)
{
    const keel::usize nc = keel::max<keel::usize>(1u, col.dims().cols());
    if (col.isString()) {
        Value out = strings::array(nrows, nc, mr);
        for (keel::usize i = 0u; i < nrows * nc; ++i)
            strings::setMissing(out, i);
        return out;
    }
    if (col.isCell()) {
        Value c = cells::create(nrows, nc, mr);
        for (keel::usize i = 0u; i < nrows * nc; ++i)
            cells::atMut(c, i) = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        return c;
    }
    if (col.isObject() && nrows > 0u) {
        const auto *s0 = objects::stateAt(col, 0u);
        if (s0 && s0->native) {
            auto nanNative = s0->native->fromScalarDouble(keel::kNaN, effAlloc(mr));
            if (nanNative) {
                keel::Array<Value> elems(effAlloc(mr));
                elems.reserve(nrows);
                for (keel::usize r = 0u; r < nrows; ++r) {
                    auto st = keel::make_arc_in<ObjectState>(effAlloc(mr), effAlloc(mr));
                    st->native = nanNative->clone(effAlloc(mr));
                    elems.push_back(objects::create(objects::classNameRef(col), keel::move(st), false, mr));
                }
                return vertcat(keel::ArrayRef<Value>(elems.data(), elems.size()), mr);
            }
        }
    }
    Value out = Value::matrix(nrows, nc, ValueType::DOUBLE, mr);
    keel::fill_n(out.dataMut<keel::f64>(), nrows * nc, keel::kNaN);
    return out;
}

static keel::String inferCallerVarName(const Value &col,
                                         const TablePayload *p,
                                         PluginContext *ctx,
                                         Environment *env,
                                         keel::Allocator *alloc)
{
    keel::String inferredName(alloc);
    Environment *caller = ctx ? ctx->callerEnv(0u) : nullptr;
    if (!caller)
        caller = env;
    if (caller && ctx) {
        ctx->forEachEnvVar(caller, [&](keel::StringRef vname, const Value &vval) {
            if (!inferredName.empty() || vname == "ans")
                return;
            const bool samePtr = col.sharesStorageWith(vval);
            if (samePtr && p->findVar(vname) < 0)
                inferredName = keel::String::from(vname, alloc);
        });
    }
    return inferredName;
}

static Value makeTableSized(keel::ArrayRef<Value> args, keel::Allocator *mr, keel::Allocator *alloc)
{
    auto p = keel::make_arc_in<TablePayload>(alloc, alloc);
    const Value &szVal = args[1];
    if (!szVal.isNumeric() || szVal.numel() != 2u)
        throw Error("table: 'Size' must be a 2-element numeric vector [numRows, numVars]",
                    0, 0, "table", "", "numkit:table:invalidSize");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto szD = coerce::viewDouble(szVal, scratch);
    const keel::usize nr = keel::as<keel::usize>(keel::max(0.0, keel::round(szD[0])));
    const keel::usize nc = keel::as<keel::usize>(keel::max(0.0, keel::round(szD[1])));
    p->nrows = nr;
    keel::Array<keel::String> vtypes(alloc), vnames(alloc), rnames(alloc), dnames(alloc);
    argcheck::ArgParser(args.slice(2u), "table", 3u)
        .unknownTag("unknownOption")
        .parse(
            argcheck::optCustom("VariableTypes", [&](const Value &val) {
                vtypes = TablePayload::extractNames(val, "table", "VariableTypes", alloc);
            }),
            argcheck::optCustom("VariableNames", [&](const Value &val) {
                vnames = TablePayload::extractNames(val, "table", "VariableNames", alloc);
            }),
            argcheck::optCustom("RowNames", [&](const Value &val) {
                rnames = TablePayload::extractNames(val, "table", "RowNames", alloc);
            }),
            argcheck::optCustom("DimensionNames", [&](const Value &val) {
                dnames = TablePayload::extractNames(val, "table", "DimensionNames", alloc);
            }));
    if (vtypes.size() != nc)
        throw Error("table: 'VariableTypes' must specify one type per variable",
                    0, 0, "table", "", "numkit:table:invalidVariableTypes");
    for (keel::usize j = 0u; j < nc; ++j) {
        const keel::String &vt = vtypes[j];
        if (vt.is_one_of_ignore_ascii_case({"double", "doublenan"})) {
            Value col = Value::matrix(nr, 1u, ValueType::DOUBLE, mr);
            if (vt.equals_ignore_ascii_case("doublenan"))
                keel::fill_n(col.dataMut<keel::f64>(), nr, keel::kNaN);
            p->cols.push_back(keel::move(col));
        } else if (vt.equals_ignore_ascii_case("logical")) {
            p->cols.push_back(Value::matrix(nr, 1u, ValueType::LOGICAL, mr));
        } else if (vt.equals_ignore_ascii_case("string")) {
            Value col = strings::array(nr, 1u, mr);
            for (keel::usize r = 0u; r < nr; ++r)
                strings::setMissing(col, r);
            p->cols.push_back(keel::move(col));
        } else if (vt.is_one_of_ignore_ascii_case({"cell", "cellstr"})) {
            Value col = cells::create(nr, 1u, mr);
            const bool isCellStr = vt.equals_ignore_ascii_case("cellstr");
            for (keel::usize r = 0u; r < nr; ++r)
                cells::atMut(col, r) = isCellStr ? Value::fromString("", mr) : Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
            p->cols.push_back(keel::move(col));
        } else {
            p->cols.push_back(Value::matrix(nr, 1u, ValueType::DOUBLE, mr));
        }
        p->varNames.push_back(keel::format_alloc(alloc, "Var{}", j + 1u));
    }
    if (!vnames.empty()) {
        TablePayload::validateUniqueNames(vnames, nc, "table", "VariableNames");
        p->varNames = keel::move(vnames);
    }
    if (!rnames.empty()) {
        TablePayload::validateUniqueNames(rnames, nr, "table", "RowNames");
        p->rowNames = keel::move(rnames);
    }
    if (!dnames.empty()) {
        TablePayload::validateUniqueNames(dnames, 2u, "table", "DimensionNames");
        p->dimNames = keel::move(dnames);
    }
    return makeTableValue(keel::move(p), mr);
}

Value makeTableWithEnv(keel::ArrayRef<Value> args,
                       PluginContext *ctx,
                       Environment *env,
                       keel::Allocator *mr)
{
    keel::Allocator *alloc = ctxAlloc(ctx, mr);
    if (args.empty())
        return makeTableValue(keel::make_arc_in<TablePayload>(alloc, alloc), mr);

    if (args.size() >= 4u && args[0].isText() && args[0].toString().equals_ignore_ascii_case("Size"))
        return makeTableSized(args, mr, alloc);

    auto p = keel::make_arc_in<TablePayload>(alloc, alloc);
    keel::usize dataEnd = args.size();
    while (dataEnd >= 2u && isKnownTableOption(args[dataEnd - 2u]))
        dataEnd -= 2u;

    for (keel::usize j = 0u; j < dataEnd; ++j) {
        const Value &col = args[j];
        const keel::usize r = col.dims().rows();
        if (j == 0u) {
            p->nrows = r;
        } else if (r != p->nrows) {
            throw Error(keel::format("table: all input variables must have the same number of rows (expected {}, got {} for argument {})",
                                     p->nrows, r, j + 1u),
                        0, 0, "table", "", "numkit:table:rowCountMismatch");
        }
        p->cols.push_back(col);
        keel::String inferred = inferCallerVarName(col, p.get(), ctx, env, alloc);
        p->varNames.push_back(inferred.empty() ? keel::format_alloc(alloc, "Var{}", j + 1u) : keel::move(inferred));
    }

    if (dataEnd < args.size()) {
        argcheck::ArgParser(args.slice(dataEnd), "table", 1u + dataEnd)
            .unknownTag("unknownOption")
            .parse(
                argcheck::optCustom("VariableNames", [&](const Value &val) {
                    auto vn = TablePayload::extractNames(val, "table", "VariableNames", alloc);
                    TablePayload::validateUniqueNames(vn, p->cols.size(), "table", "VariableNames");
                    p->varNames = keel::move(vn);
                }),
                argcheck::optCustom("RowNames", [&](const Value &val) {
                    if (val.isEmpty()) {
                        p->rowNames.clear();
                    } else {
                        auto rn = TablePayload::extractNames(val, "table", "RowNames", alloc);
                        TablePayload::validateUniqueNames(rn, p->nrows, "table", "RowNames");
                        p->rowNames = keel::move(rn);
                    }
                }),
                argcheck::optCustom("DimensionNames", [&](const Value &val) {
                    auto dn = TablePayload::extractNames(val, "table", "DimensionNames", alloc);
                    TablePayload::validateUniqueNames(dn, 2u, "table", "DimensionNames");
                    p->dimNames = keel::move(dn);
                }),
                argcheck::optCustom("VariableUnits", [&](const Value &val) {
                    p->varUnits = TablePayload::extractNames(val, "table", "VariableUnits", alloc);
                }),
                argcheck::optCustom("VariableDescriptions", [&](const Value &val) {
                    p->varDescriptions = TablePayload::extractNames(val, "table", "VariableDescriptions", alloc);
                }));
    }
    return makeTableValue(keel::move(p), mr);
}

Value makeTimetableWithEnv(keel::ArrayRef<Value> args,
                           PluginContext *ctx,
                           Environment *env,
                           keel::Allocator *mr)
{
    keel::Allocator *alloc = ctxAlloc(ctx, mr);
    auto p = keel::make_arc_in<TablePayload>(alloc, alloc);
    p->isTimetable = true;
    if (args.empty())
        return makeTableValue(keel::move(p), mr);

    keel::usize dataEnd = args.size();
    while (dataEnd >= 2u && args[dataEnd - 2u].isText()
           && (isKnownTableOption(args[dataEnd - 2u])
               || args[dataEnd - 2u].toString().equals_ignore_ascii_case("RowTimes"))) {
        dataEnd -= 2u;
    }
    keel::usize startCol = 0u;
    if (dataEnd > 0u && args[0].isObject()
        && (objects::classNameRef(args[0]) == "datetime" || objects::classNameRef(args[0]) == "duration")) {
        p->rowTimes = (args[0].dims().rows() == 1u && args[0].dims().cols() > 1u)
                    ? objects::reshape(args[0], Dims(args[0].numel(), 1u), mr)
                    : args[0];
        p->nrows = args[0].numel();
        startCol = 1u;
    }
    for (keel::usize j = startCol; j < dataEnd; ++j) {
        const Value &col = args[j];
        const keel::usize r = col.dims().rows();
        if (j == startCol && p->rowTimes.isEmpty())
            p->nrows = r;
        p->cols.push_back(col);
        keel::String inferred = inferCallerVarName(col, p.get(), ctx, env, alloc);
        p->varNames.push_back(inferred.empty() ? keel::format_alloc(alloc, "Var{}", j - startCol + 1u)
                                               : keel::move(inferred));
    }
    if (dataEnd < args.size()) {
        argcheck::ArgParser(args.slice(dataEnd), "timetable", 1u + dataEnd)
            .unknownTag("unknownOption")
            .parse(
                argcheck::optCustom("VariableNames", [&](const Value &val) {
                    p->varNames = TablePayload::extractNames(val, "timetable", "VariableNames", alloc);
                }),
                argcheck::optCustom("RowTimes", [&](const Value &val) {
                    p->rowTimes = val;
                    p->nrows = val.numel();
                }),
                argcheck::optCustom("DimensionNames", [&](const Value &val) {
                    p->dimNames = TablePayload::extractNames(val, "timetable", "DimensionNames", alloc);
                    if (!p->dimNames.empty())
                        p->rowTimesName = p->dimNames[0].clone(alloc);
                }),
                argcheck::optCustom("RowNames", [](const Value &) {}),
                argcheck::optCustom("VariableUnits", [](const Value &) {}),
                argcheck::optCustom("VariableDescriptions", [](const Value &) {}));
    }
    return makeTableValue(keel::move(p), mr);
}

void initTableProps(BuiltinClass &c)
{
    c.isHandle = false;
    c.propNames.push_back(keel::String::from("Properties"));

    c.propGet = [](const Value &self, keel::StringRef name, Value &out,
                   CallContext &ctx) -> bool {
        const TablePayload *p = tableCst(self);
        if (!p)
            return false;
        keel::Allocator *mr = ctxAlloc(ctx.engine);
        if (name == "Properties") {
            out = p->buildProperties(mr);
            return true;
        }
        if (p->isTimetable && (name == p->rowTimesName || name == "Time")) {
            out = p->rowTimes;
            return true;
        }
        if (!p->dimNames.empty() && name == p->dimNames[0]) {
            if (p->rowNames.empty()) {
                out = cells::create(0u, 0u, mr);
            } else {
                out = cells::create(p->rowNames.size(), 1u, mr);
                for (keel::usize i = 0u; i < p->rowNames.size(); ++i)
                    cells::atMut(out, i) = Value::fromString(p->rowNames[i], mr);
            }
            return true;
        }
        if (p->dimNames.size() > 1u && name == p->dimNames[1]) {
            keel::Array<keel::usize> rIdx(mr), colIdx(mr);
            rIdx.resize(p->nrows);
            keel::iota(rIdx.begin(), rIdx.end(), keel::usize{0});
            colIdx.resize(p->width());
            keel::iota(colIdx.begin(), colIdx.end(), keel::usize{0});
            out = extractBraceArray(p, rIdx.as_ref(), colIdx.as_ref(), mr);
            return true;
        }
        const keel::i32 idx = p->findVar(name);
        if (idx >= 0) {
            out = p->cols[keel::as<keel::usize>(idx)];
            return true;
        }
        if (p->isTimetable) {
            keel::String low = keel::String::from(name);
            low.to_ascii_lower_in_place();
            if (low.find("date") != keel::kInvalidIndex || low.find("time") != keel::kInvalidIndex) {
                out = p->rowTimes;
                return true;
            }
            if (p->width() == 1u && p->varNames[0] == "Var1") {
                out = p->cols[0];
                return true;
            }
        }
        return false;
    };

    c.propSet = [](Value &self, keel::StringRef name, const Value &val,
                   CallContext &) -> bool {
        TablePayload *p = tableMut(self);
        if (!p)
            return false;
        if (name == "Properties") {
            p->applyProperties(val);
            return true;
        }
        if (p->isTimetable && (name == p->rowTimesName || name == "Time")) {
            p->rowTimes = val;
            return true;
        }
        if (!p->dimNames.empty() && name == p->dimNames[0]) {
            if (val.isEmpty()) {
                p->rowNames.clear();
            } else {
                auto rn = TablePayload::extractNames(val, "table", "RowNames");
                TablePayload::validateUniqueNames(rn, p->nrows, "table", "RowNames");
                p->rowNames = keel::move(rn);
            }
            return true;
        }
        const keel::i32 idx = p->findVar(name);
        if (idx >= 0 && val.isEmpty() && !val.isObject()
            && val.dims().rows() == 0u && val.dims().cols() == 0u && p->nrows > 0u) {
            const auto uidx = keel::as<keel::usize>(idx);
            p->varNames.remove_at(uidx);
            p->cols.remove_at(uidx);
            if (uidx < p->varUnits.size())
                p->varUnits.remove_at(uidx);
            if (uidx < p->varDescriptions.size())
                p->varDescriptions.remove_at(uidx);
            if (p->cols.empty() && p->rowNames.empty())
                p->nrows = 0u;
            return true;
        }
        if (p->cols.empty() && p->nrows == 0u) {
            p->nrows = val.dims().rows();
        } else if (val.dims().rows() != p->nrows) {
            throw Error(keel::format("table: assigned variable '{}' must have {} rows (got {})",
                                     name, p->nrows, val.dims().rows()),
                        0, 0, "table", "", "numkit:table:rowCountMismatch");
        }
        if (idx >= 0) {
            p->cols[keel::as<keel::usize>(idx)] = val;
        } else {
            p->varNames.push_back(keel::String::from(name));
            p->cols.push_back(val);
        }
        return true;
    };
}

} // namespace numkit::table::detail

namespace numkit::table {

Value makeTable(keel::ArrayRef<Value> args, PluginContext *ctx, keel::Allocator *mr)
{
    return detail::makeTableWithEnv(args, ctx, nullptr, mr);
}

Value makeTimetable(keel::ArrayRef<Value> args, PluginContext *ctx, keel::Allocator *mr)
{
    return detail::makeTimetableWithEnv(args, ctx, nullptr, mr);
}

} // namespace numkit::table
