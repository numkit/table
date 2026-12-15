// src/table_index.cpp
//
// Table/timetable subscripting, brace indexing, size/shape queries, and concatenation.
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
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/string_ops.hpp>

namespace numkit::table::detail {

static Value concatColumnVert(const Value &c1, const Value &c2, keel::Allocator *mr)
{
    const keel::usize nc = c1.dims().cols();
    const keel::usize nr1 = c1.dims().rows(), nr2 = c2.dims().rows();
    const keel::usize totR = nr1 + nr2;
    if (c1.isObject() && c2.isObject()) {
        Value pair[2] = {c1, c2};
        return vertcat(keel::ArrayRef<Value>(pair, 2u), mr);
    }
    if (c1.isCell() && c2.isCell()) {
        Value col = numkit::cells::create(totR, nc, mr);
        for (keel::usize cc = 0u; cc < nc; ++cc) {
            for (keel::usize r = 0u; r < nr1; ++r) numkit::cells::atMut(col, r + cc * totR) = numkit::cells::at(c1, r + cc * nr1);
            for (keel::usize r = 0u; r < nr2; ++r) numkit::cells::atMut(col, (nr1 + r) + cc * totR) = numkit::cells::at(c2, r + cc * nr2);
        }
        return col;
    }
    if (c1.isString() && c2.isString()) {
        Value col = numkit::strings::array(totR, nc, mr);
        for (keel::usize cc = 0u; cc < nc; ++cc) {
            for (keel::usize r = 0u; r < nr1; ++r) numkit::strings::copySlot(col, r + cc * totR, c1, r + cc * nr1);
            for (keel::usize r = 0u; r < nr2; ++r) numkit::strings::copySlot(col, (nr1 + r) + cc * totR, c2, r + cc * nr2);
        }
        return col;
    }
    if (c1.isLogical() && c2.isLogical()) {
        Value col = Value::matrix(totR, nc, ValueType::LOGICAL, mr);
        for (keel::usize cc = 0u; cc < nc; ++cc) {
            for (keel::usize r = 0u; r < nr1; ++r) col.logicalSpanMut().data()[r + cc * totR] = c1.logicalSpan().data()[r + cc * nr1];
            for (keel::usize r = 0u; r < nr2; ++r) col.logicalSpanMut().data()[(nr1 + r) + cc * totR] = c2.logicalSpan().data()[r + cc * nr2];
        }
        return col;
    }
    Value col = Value::matrix(totR, nc, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto v1 = numkit::coerce::viewDouble(c1, scratch);
    const auto v2 = numkit::coerce::viewDouble(c2, scratch);
    for (keel::usize cc = 0u; cc < nc; ++cc) {
        for (keel::usize r = 0u; r < nr1; ++r) col.dataMut<keel::f64>()[r + cc * totR] = v1[r + cc * nr1];
        for (keel::usize r = 0u; r < nr2; ++r) col.dataMut<keel::f64>()[(nr1 + r) + cc * totR] = v2[r + cc * nr2];
    }
    return col;
}

void initTableIndexingAndOps(BuiltinClass &c)
{
    c.subsref = [](Value &self, keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> out,
                   CallContext &ctx) {
        const TablePayload *p = tableCst(self);
        if (!p)
            throw numkit::Error("table: invalid table payload");
        keel::Allocator *mr = ctxAlloc(ctx.engine);
        keel::Allocator *alloc = effAlloc(mr);
        if (args.empty() || args.size() > 2u)
            throw Error("table: parenthesis indexing requires 1 or 2 subscripts",
                        0, 0, "table", "", "numkit:table:invalidIndexing");
        keel::Array<keel::usize> rIdx = resolveTableSubscript(args[0], p->nrows, p->rowNames, false, "table");
        keel::Array<keel::usize> cIdx;
        if (args.size() == 1u) {
            cIdx.resize(p->width());
            keel::iota(cIdx.begin(), cIdx.end(), keel::usize{0});
        } else {
            cIdx = resolveTableSubscript(args[1], p->width(), p->varNames, true, "table");
        }

        auto sub = keel::make_arc_in<TablePayload>(alloc, alloc);
        sub->nrows = rIdx.size();
        sub->dimNames = p->dimNames.clone(alloc);
        sub->description = p->description.clone(alloc);
        sub->isTimetable = p->isTimetable;
        sub->rowTimesName = p->rowTimesName.clone(alloc);
        if (!p->rowTimes.isEmpty())
            sub->rowTimes = sliceColumnRows(p->rowTimes, rIdx.as_ref(), mr);
        for (keel::usize ci : cIdx) {
            sub->varNames.push_back(p->varNames[ci].clone(alloc));
            sub->cols.push_back(sliceColumnRows(p->cols[ci], rIdx.as_ref(), mr));
            if (ci < p->varUnits.size())
                sub->varUnits.push_back(p->varUnits[ci].clone(alloc));
            if (ci < p->varDescriptions.size())
                sub->varDescriptions.push_back(p->varDescriptions[ci].clone(alloc));
        }
        if (!p->rowNames.empty()) {
            for (keel::usize ri : rIdx)
                sub->rowNames.push_back(p->rowNames[ri].clone(alloc));
        }
        if (!out.empty())
            out[0] = makeTableValue(keel::move(sub), mr);
    };

    c.subsasgn = [](Value &self, keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>,
                    CallContext &ctx) {
        TablePayload *p = tableMut(self);
        if (!p)
            throw numkit::Error("table: invalid table payload");
        keel::Allocator *mr = ctxAlloc(ctx.engine);
        keel::Allocator *alloc = effAlloc(mr);
        if (args.size() < 2u || args.size() > 3u)
            throw Error("table: parenthesis assignment requires 1 or 2 subscripts",
                        0, 0, "table", "", "numkit:table:invalidIndexing");
        const Value &rhs = args[args.size() - 1u];
        const Value &rSub = args[0];
        const bool rIsAll = (rSub.isChar() && rSub.toString() == ":");
        const bool cIsAll = (args.size() == 2u) || (args[1].isChar() && args[1].toString() == ":");

        keel::Array<keel::usize> rIdx = resolveTableSubscript(rSub, p->nrows, p->rowNames, false, "table");
        keel::Array<keel::usize> cIdx;
        if (args.size() == 2u) {
            cIdx.resize(p->width());
            keel::iota(cIdx.begin(), cIdx.end(), keel::usize{0});
        } else {
            cIdx = resolveTableSubscript(args[1], p->width(), p->varNames, true, "table");
        }

        if (rhs.isEmpty() && !rhs.isObject() && rhs.dims().rows() == 0u && rhs.dims().cols() == 0u) {
            if (cIsAll && !rIsAll) {
                keel::Array<keel::u8> drop(alloc);
                drop.assign(p->nrows, 0u);
                for (keel::usize ri : rIdx)
                    if (ri < p->nrows) drop[ri] = 1u;
                keel::Array<keel::usize> keep(alloc);
                for (keel::usize i = 0u; i < p->nrows; ++i)
                    if (!drop[i]) keep.push_back(i);
                for (auto &col : p->cols)
                    col = sliceColumnRows(col, keep.as_ref(), mr);
                if (!p->rowNames.empty()) {
                    keel::Array<keel::String> nrn(alloc);
                    for (keel::usize i : keep) nrn.push_back(p->rowNames[i].clone(alloc));
                    p->rowNames = keel::move(nrn);
                }
                p->nrows = keep.size();
                return;
            }
            if (rIsAll && !cIsAll) {
                keel::Array<keel::u8> drop(alloc);
                drop.assign(p->width(), 0u);
                for (keel::usize ci : cIdx)
                    if (ci < p->width()) drop[ci] = 1u;
                keel::Array<keel::String> nvn(alloc);
                keel::Array<Value> ncols(alloc);
                for (keel::usize j = 0u; j < p->width(); ++j) {
                    if (!drop[j]) {
                        nvn.push_back(p->varNames[j].clone(alloc));
                        ncols.push_back(p->cols[j]);
                    }
                }
                p->varNames = keel::move(nvn);
                p->cols = keel::move(ncols);
                if (p->cols.empty() && p->rowNames.empty())
                    p->nrows = 0u;
                return;
            }
        }

        if (const TablePayload *rp = tableCst(rhs)) {
            if (rp->width() != cIdx.size() || rp->nrows != rIdx.size())
                throw Error("table: RHS table dimensions must match indexed target",
                            0, 0, "table", "", "numkit:table:subsasgnShapeMismatch");
            for (keel::usize k = 0u; k < cIdx.size(); ++k) {
                Value &col = p->cols[cIdx[k]];
                keel::Array<keel::usize> allC(alloc);
                allC.resize(col.dims().cols());
                keel::iota(allC.begin(), allC.end(), keel::usize{0});
                indexSet2D(col, rIdx.data(), rIdx.size(), allC.data(), allC.size(), rp->cols[k]);
            }
            return;
        }
        if (rhs.isCell()) {
            if (rhs.dims().rows() != rIdx.size() || rhs.dims().cols() != cIdx.size())
                throw Error("table: RHS cell dimensions must match indexed target",
                            0, 0, "table", "", "numkit:table:subsasgnShapeMismatch");
            for (keel::usize k = 0u; k < cIdx.size(); ++k) {
                Value &col = p->cols[cIdx[k]];
                if (col.isCell()) {
                    for (keel::usize i = 0u; i < rIdx.size(); ++i)
                        numkit::cells::atMut(col, rIdx[i]) = numkit::cells::at(rhs, i + k * rIdx.size());
                } else {
                    for (keel::usize i = 0u; i < rIdx.size(); ++i) {
                        keel::usize r1 = rIdx[i], c0 = 0u;
                        indexSet2D(col, &r1, 1u, &c0, 1u, numkit::cells::at(rhs, i + k * rIdx.size()));
                    }
                }
            }
            return;
        }
        throw Error("table: RHS of '()' assignment must be a table, cell array, or []",
                    0, 0, "table", "", "numkit:table:invalidSubsasgnRHS");
    };

    c.methods.put(keel::String::from("__brace_get"),
        [](Value &self, keel::ArrayRef<Value> args, keel::usize,
           keel::MutArrayRef<Value> out, CallContext &ctx) {
        const TablePayload *p = tableCst(self);
        keel::Allocator *mr = ctxAlloc(ctx.engine);
        if (args.empty() || args.size() > 2u)
            throw Error("table: brace indexing requires 1 or 2 subscripts",
                        0, 0, "table", "", "numkit:table:invalidBraceIndexing");
        keel::Array<keel::usize> rIdx = resolveTableSubscript(args[0], p->nrows, p->rowNames, false, "table");
        keel::Array<keel::usize> cIdx;
        if (args.size() == 1u) {
            cIdx.resize(p->width());
            keel::iota(cIdx.begin(), cIdx.end(), keel::usize{0});
        } else {
            cIdx = resolveTableSubscript(args[1], p->width(), p->varNames, true, "table");
        }
        out[0] = extractBraceArray(p, rIdx.as_ref(), cIdx.as_ref(), mr);
    });

    c.methods.put(keel::String::from("__brace_set"),
        [](Value &self, keel::ArrayRef<Value> args, keel::usize,
           keel::MutArrayRef<Value>, CallContext &) {
        TablePayload *p = tableMut(self);
        if (args.size() < 2u || args.size() > 3u)
            throw Error("table: brace assignment requires 1 or 2 subscripts",
                        0, 0, "table", "", "numkit:table:invalidBraceIndexing");
        const Value &rhs = args[args.size() - 1u];
        keel::Array<keel::usize> rIdx = resolveTableSubscript(args[0], p->nrows, p->rowNames, false, "table");
        keel::Array<keel::usize> cIdx;
        if (args.size() == 2u) {
            cIdx.resize(p->width());
            keel::iota(cIdx.begin(), cIdx.end(), keel::usize{0});
        } else {
            cIdx = resolveTableSubscript(args[1], p->width(), p->varNames, true, "table");
        }
        if (cIdx.size() == 1u) {
            Value &col = p->cols[cIdx[0]];
            keel::Array<keel::usize> allC;
            allC.resize(col.dims().cols());
            keel::iota(allC.begin(), allC.end(), keel::usize{0});
            indexSet2D(col, rIdx.data(), rIdx.size(), allC.data(), allC.size(), rhs);
            return;
        }
        for (keel::usize k = 0u; k < cIdx.size(); ++k) {
            Value &col = p->cols[cIdx[k]];
            keel::Array<keel::usize> allC;
            allC.resize(col.dims().cols());
            keel::iota(allC.begin(), allC.end(), keel::usize{0});
            if (rhs.isScalar()) {
                indexSet2D(col, rIdx.data(), rIdx.size(), allC.data(), allC.size(), rhs);
            } else {
                keel::Array<keel::usize> rhsRows;
                rhsRows.resize(rIdx.size());
                keel::iota(rhsRows.begin(), rhsRows.end(), keel::usize{0});
                Value colSlice = indexGet2D(rhs, rhsRows.data(), rhsRows.size(), &k, 1u, nullptr);
                indexSet2D(col, rIdx.data(), rIdx.size(), allC.data(), allC.size(), colSlice);
            }
        }
    });

    c.methods.put(keel::String::from("__end"),
        [](Value &self, keel::ArrayRef<Value> args, keel::usize,
           keel::MutArrayRef<Value> out, CallContext &ctx) {
        const TablePayload *p = tableCst(self);
        keel::Allocator *mr = ctxAlloc(ctx.engine);
        const keel::i32 dim = args.size() >= 1u ? keel::as<keel::i32>(keel::round_i64(args[0].toScalar())) : 0;
        const keel::i32 ndims = args.size() >= 2u ? keel::as<keel::i32>(keel::round_i64(args[1].toScalar())) : 2;
        if (ndims == 1 || dim == 0)
            out[0] = Value::scalar(keel::as<keel::f64>(p->nrows), mr);
        else if (dim == 1)
            out[0] = Value::scalar(keel::as<keel::f64>(p->width()), mr);
        else
            out[0] = Value::scalar(1.0, mr);
    });

    c.methods.put(keel::String::from("height"),
        [](Value &self, keel::ArrayRef<Value>, keel::usize,
           keel::MutArrayRef<Value> out, CallContext &ctx) {
        out[0] = Value::scalar(keel::as<keel::f64>(tableCst(self)->nrows), ctxAlloc(ctx.engine));
    });
    c.methods.put(keel::String::from("width"),
        [](Value &self, keel::ArrayRef<Value>, keel::usize,
           keel::MutArrayRef<Value> out, CallContext &ctx) {
        out[0] = Value::scalar(keel::as<keel::f64>(tableCst(self)->width()), ctxAlloc(ctx.engine));
    });
    c.methods.put(keel::String::from("numel"),
        [](Value &self, keel::ArrayRef<Value>, keel::usize,
           keel::MutArrayRef<Value> out, CallContext &ctx) {
        const TablePayload *p = tableCst(self);
        out[0] = Value::scalar(keel::as<keel::f64>(p->nrows * p->width()), ctxAlloc(ctx.engine));
    });
    c.methods.put(keel::String::from("ndims"),
        [](Value &, keel::ArrayRef<Value>, keel::usize,
           keel::MutArrayRef<Value> out, CallContext &ctx) {
        out[0] = Value::scalar(2.0, ctxAlloc(ctx.engine));
    });
    c.methods.put(keel::String::from("isempty"),
        [](Value &self, keel::ArrayRef<Value>, keel::usize,
           keel::MutArrayRef<Value> out, CallContext &ctx) {
        const TablePayload *p = tableCst(self);
        out[0] = Value::logicalScalar(p->nrows == 0u || p->width() == 0u, ctxAlloc(ctx.engine));
    });
    c.methods.put(keel::String::from("length"),
        [](Value &self, keel::ArrayRef<Value>, keel::usize,
           keel::MutArrayRef<Value> out, CallContext &ctx) {
        const TablePayload *p = tableCst(self);
        const keel::usize len = (p->nrows == 0u || p->width() == 0u) ? 0u : keel::max(p->nrows, p->width());
        out[0] = Value::scalar(keel::as<keel::f64>(len), ctxAlloc(ctx.engine));
    });
    c.methods.put(keel::String::from("size"),
        [](Value &self, keel::ArrayRef<Value> args, keel::usize nargout,
           keel::MutArrayRef<Value> out, CallContext &ctx) {
        const TablePayload *p = tableCst(self);
        keel::Allocator *mr = ctxAlloc(ctx.engine);
        if (!args.empty()) {
            const keel::i32 d = argcheck::dimArg(args[0], "size");
            const keel::f64 v = (d == 1) ? keel::as<keel::f64>(p->nrows)
                              : (d == 2) ? keel::as<keel::f64>(p->width())
                                         : 1.0;
            out[0] = Value::scalar(v, mr);
            return;
        }
        if (nargout > 1u) {
            out[0] = Value::scalar(keel::as<keel::f64>(p->nrows), mr);
            out[1] = Value::scalar(keel::as<keel::f64>(p->width()), mr);
            for (keel::usize i = 2u; i < nargout; ++i)
                out[i] = Value::scalar(1.0, mr);
            return;
        }
        Value sz = Value::matrix(1u, 2u, ValueType::DOUBLE, mr);
        sz.dataMut<keel::f64>()[0] = keel::as<keel::f64>(p->nrows);
        sz.dataMut<keel::f64>()[1] = keel::as<keel::f64>(p->width());
        out[0] = keel::move(sz);
    });

    auto horzcatFn = [](Value &lhs, keel::ArrayRef<Value> args, keel::usize,
                        keel::MutArrayRef<Value> outs, CallContext &ctx) {
        const TablePayload *lp = tableCst(lhs);
        keel::Allocator *mr = ctxAlloc(ctx.engine);
        keel::Allocator *alloc = effAlloc(mr);
        if (!lp)
            throw Error("table: horzcat requires table operands", 0, 0, "horzcat", "", "numkit:table:horzcatType");
        auto out = lp->cloneTable(alloc);
        for (keel::usize k = 0u; k < args.size(); ++k) {
            const TablePayload *rp = tableCst(args[k]);
            if (!rp)
                throw Error("table: horzcat requires table operands", 0, 0, "horzcat", "", "numkit:table:horzcatType");
            if (out->nrows != rp->nrows && !(out->nrows == 0u && out->width() == 0u)
                && !(rp->nrows == 0u && rp->width() == 0u))
                throw Error("table: all tables in horizontal concatenation must have the same height",
                            0, 0, "horzcat", "", "numkit:table:horzcatRowMismatch");
            if (out->nrows == 0u && out->width() == 0u)
                out->nrows = rp->nrows;
            for (keel::usize j = 0u; j < rp->width(); ++j) {
                if (out->findVar(rp->varNames[j]) >= 0)
                    throw Error(keel::format("table: duplicate variable name '{}' in horzcat", rp->varNames[j]),
                                0, 0, "horzcat", "", "numkit:table:duplicateVarName");
                out->varNames.push_back(rp->varNames[j].clone(alloc));
                out->cols.push_back(rp->cols[j]);
            }
            if (out->rowNames.empty() && !rp->rowNames.empty())
                out->rowNames = rp->rowNames.clone(alloc);
        }
        outs[0] = makeTableValue(keel::move(out), mr);
    };
    c.ops.put(keel::String::from("horzcat"), horzcatFn);
    c.methods.put(keel::String::from("horzcat"), horzcatFn);

    auto vertcatFn = [](Value &lhs, keel::ArrayRef<Value> args, keel::usize,
                        keel::MutArrayRef<Value> outs, CallContext &ctx) {
        const TablePayload *lp = tableCst(lhs);
        keel::Allocator *mr = ctxAlloc(ctx.engine);
        keel::Allocator *alloc = effAlloc(mr);
        if (!lp)
            throw Error("table: vertcat requires table operands", 0, 0, "vertcat", "", "numkit:table:vertcatType");
        auto out = lp->cloneTable(alloc);
        for (keel::usize k = 0u; k < args.size(); ++k) {
            const TablePayload *rp = tableCst(args[k]);
            if (!rp)
                throw Error("table: vertcat requires table operands", 0, 0, "vertcat", "", "numkit:table:vertcatType");
            if (out->nrows == 0u && out->width() == 0u) {
                out = rp->cloneTable(alloc);
                continue;
            }
            if (rp->nrows == 0u && rp->width() == 0u)
                continue;
            if (out->width() != rp->width())
                throw Error("table: all tables in vertical concatenation must have the same width",
                            0, 0, "vertcat", "", "numkit:table:vertcatWidthMismatch");
            out->nrows += rp->nrows;
            for (keel::usize j = 0u; j < out->width(); ++j) {
                const keel::i32 rj = rp->findVar(out->varNames[j]);
                if (rj < 0)
                    throw Error(keel::format("table: variable '{}' not found in second table during vertcat", out->varNames[j]),
                                0, 0, "vertcat", "", "numkit:table:vertcatVarMismatch");
                out->cols[j] = concatColumnVert(out->cols[j], rp->cols[keel::as<keel::usize>(rj)], mr);
            }
            if (!out->rowNames.empty() && !rp->rowNames.empty()) {
                for (const auto &rn : rp->rowNames)
                    out->rowNames.push_back(rn.clone(alloc));
            } else {
                out->rowNames.clear();
            }
        }
        outs[0] = makeTableValue(keel::move(out), mr);
    };
    c.ops.put(keel::String::from("vertcat"), vertcatFn);
    c.methods.put(keel::String::from("vertcat"), vertcatFn);

    c.dispText = &renderTableDisp;
}

} // namespace numkit::table::detail
