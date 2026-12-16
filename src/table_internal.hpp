// src/table_internal.hpp
//
// Internal shared helpers and registration entrypoints for numkit::table.
#pragma once

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/ref.h>
#include <keel/smart_ptr.h>
#include <keel/string.h>

#include <numkit/sys/plugin.hpp>
#include <numkit/table.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/object.hpp>
#include <numkit/value/table_payload.hpp>
#include <numkit/value/value.hpp>

namespace numkit::table::detail {

inline keel::Allocator *effAlloc(keel::Allocator *mr) noexcept
{
    return mr ? mr : keel::default_allocator();
}

inline keel::Allocator *ctxAlloc(PluginContext *ctx, keel::Allocator *mr = nullptr) noexcept
{
    if (mr) return mr;
    return ctx ? ctx->allocator() : keel::default_allocator();
}

inline const TablePayload *tableCst(const Value &v)
{
    return tablePayloadConst(v);
}

inline TablePayload *tableMut(Value &v)
{
    return tablePayloadMut(v);
}

bool isSingleText(const Value &v);
bool isKnownTableOption(const Value &v);

Value sliceColumnRows(const Value &col, keel::ArrayRef<keel::usize> rIdx, keel::Allocator *mr);
keel::Arc<TablePayload> sliceTableRows(const TablePayload *p,
                                       keel::ArrayRef<keel::usize> rIdx,
                                       keel::Allocator *mr);
keel::Array<keel::usize> resolveTableSubscript(const Value &sub,
                                               keel::usize limit,
                                               const keel::Array<keel::String> &names,
                                               bool isColDim,
                                               keel::StringRef fn);
Value extractBraceArray(const TablePayload *p,
                        keel::ArrayRef<keel::usize> rIdx,
                        keel::ArrayRef<keel::usize> colIdx,
                        keel::Allocator *mr);
keel::String formatTableCell(const Value &col, keel::usize row);
keel::i32 compareColumnRows(const Value &col, keel::usize r1, keel::usize r2);
keel::String renderTableDisp(const Value &self);
Value makeMissingColumnLike(const Value &col, keel::usize nrows, keel::Allocator *mr);

Value makeTableWithEnv(keel::ArrayRef<Value> args,
                       PluginContext *ctx,
                       Environment *env,
                       keel::Allocator *mr);
Value makeTimetableWithEnv(keel::ArrayRef<Value> args,
                           PluginContext *ctx,
                           Environment *env,
                           keel::Allocator *mr);

void outerjoinCtx(const Value &left,
                  const Value &right,
                  keel::ArrayRef<Value> opts,
                  PluginContext *ctx,
                  Environment *env,
                  keel::MutArrayRef<Value> outs,
                  keel::Allocator *mr);

void initTableProps(BuiltinClass &c);
void initTableIndexingAndOps(BuiltinClass &c);
void attachTableGroupMethods(BuiltinClass &c);
void registerCategoricalClass(PluginContext &ctx);
void registerTableClasses(PluginContext &ctx);

} // namespace numkit::table::detail
