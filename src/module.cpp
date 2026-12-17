// src/module.cpp
//
// Registration table and dynamic plugin entry point for numkit_table.
#include <keel/ref.h>

#include <numkit/sys/bind.hpp>
#include <numkit/sys/plugin.hpp>
#include <numkit/table.hpp>

#include "table_internal.hpp"

namespace numkit::table {

namespace {

using SortrowsFn = void (*)(const Value &, keel::ArrayRef<Value>, keel::MutArrayRef<Value>, keel::Allocator *);
using TopkrowsFn = void (*)(const Value &, const Value &, keel::ArrayRef<Value>, keel::MutArrayRef<Value>, keel::Allocator *);
using StackFn = void (*)(const Value &, const Value &, keel::ArrayRef<Value>, keel::MutArrayRef<Value>, keel::Allocator *);
using UnstackFn = void (*)(const Value &, const Value &, const Value &, keel::ArrayRef<Value>, keel::MutArrayRef<Value>, keel::Allocator *);
using InnerjoinFn = void (*)(const Value &, const Value &, keel::ArrayRef<Value>, keel::MutArrayRef<Value>, keel::Allocator *);
using JoinFn = void (*)(const Value &, const Value &, keel::ArrayRef<Value>, keel::MutArrayRef<Value>, keel::Allocator *);
void outerjoinCtxEntry(const Value &left, const Value &right, keel::ArrayRef<Value> opts,
                         PluginContext *pctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    detail::outerjoinCtx(left, right, opts, pctx, nullptr, outs, mr);
}

using OuterjoinFn = void (*)(const Value &, const Value &, keel::ArrayRef<Value>, PluginContext *, keel::MutArrayRef<Value>, keel::Allocator *);
using RetimeFn = Value (*)(const Value &, const Value &, const Value &, keel::ArrayRef<Value>, keel::Allocator *);
using Array2TableFn = Value (*)(const Value &, keel::ArrayRef<Value>, keel::Allocator *);
using Cell2TableFn = Value (*)(const Value &, keel::ArrayRef<Value>, keel::Allocator *);
using Struct2TableFn = Value (*)(const Value &, keel::ArrayRef<Value>, keel::Allocator *);
using Table2StructFn = Value (*)(const Value &, keel::ArrayRef<Value>, keel::Allocator *);
using AddvarsFn = Value (*)(const Value &, const Value &, keel::ArrayRef<Value>, keel::Allocator *);
using CategoricalFn = Value (*)(const Value &, keel::ArrayRef<Value>, keel::Allocator *);
using CategoriesFn = Value (*)(const Value &, keel::ArrayRef<Value>, keel::Allocator *);
using AddcatsFn = Value (*)(const Value &, const Value &, keel::ArrayRef<Value>, keel::Allocator *);
using SplitvarsFn = Value (*)(const Value &, keel::ArrayRef<Value>, keel::Allocator *);
using MergevarsFn = Value (*)(const Value &, const Value &, keel::ArrayRef<Value>, keel::Allocator *);
using SyncFn = Value (*)(const Value &, keel::ArrayRef<Value>, keel::Allocator *);
using VarfunFn = Value (*)(const Value &, const Value &, keel::ArrayRef<Value>, PluginContext *, keel::Allocator *);
using RowfunFn = Value (*)(const Value &, const Value &, keel::ArrayRef<Value>, PluginContext *, keel::Allocator *);

constexpr BuiltinEntry kTableEntries[] = {
    sys::entryMultiOpts<"innerjoin", 2u, 3u, static_cast<InnerjoinFn>(&innerjoin)>(),
    sys::entryMultiOptsCtx<"outerjoin", 2u, 3u, &outerjoinCtxEntry>(),
    sys::entryOpts<"retime", 2u, 3u, static_cast<RetimeFn>(&retime)>(),
    sys::entryOpts<"synchronize", 2u, 1u, static_cast<SyncFn>(&synchronize)>(),
    sys::entry<"istable", &istable>(),
    sys::entry<"istimetable", &istimetable>(),
    sys::entry<"istabular", &istabular>(),
    sys::entry<"iscategorical", &iscategorical>(),
    sys::entryN<"isordinal", 0u, 1u, &isordinal>(),
    sys::entry<"isprotected", &isprotected>(),
    sys::entry<"isundefined", &isundefined>(),
    sys::entry<"iscategory", &iscategory>(),
    sys::entryOpts<"addcats", 2u, static_cast<AddcatsFn>(&addcats)>(),
    sys::entryN<"removecats", 1u, 2u, &removecats>(),
    sys::entryN<"renamecats", 2u, 3u, &renamecats>(),
    sys::entryN<"reordercats", 1u, 2u, &reordercats>(),
    sys::entryN<"mergecats", 2u, 3u, &mergecats>(),
    sys::entry<"countcats", &countcats, 1u>(),
    sys::entry<"height", &height>(),
    sys::entry<"width", &width>(),
    sys::entry<"table2array", &table2array>(),
    sys::entryOpts<"array2table", 1u, static_cast<Array2TableFn>(&array2table)>(),
    sys::entryOpts<"cell2table", 1u, static_cast<Cell2TableFn>(&cell2table)>(),
    sys::entry<"table2cell", &table2cell>(),
    sys::entryOpts<"struct2table", 1u, static_cast<Struct2TableFn>(&struct2table)>(),
    sys::entryOpts<"table2struct", 1u, static_cast<Table2StructFn>(&table2struct)>(),
    sys::entryOpts<"addvars", 2u, static_cast<AddvarsFn>(&addvars)>(),
    sys::entry<"removevars", &removevars>(),
    sys::entry<"renamevars", &renamevars>(),
    sys::entry<"movevars", &movevars>(),
    sys::entryOpts<"splitvars", 1u, static_cast<SplitvarsFn>(&splitvars)>(),
    sys::entryOpts<"mergevars", 2u, static_cast<MergevarsFn>(&mergevars)>(),
    sys::entryMultiOpts<"stack", 2u, 2u, static_cast<StackFn>(&stack)>(),
    sys::entryMultiOpts<"unstack", 3u, 2u, static_cast<UnstackFn>(&unstack)>(),
    sys::entryOpts<"categorical", 1u, static_cast<CategoricalFn>(&categorical)>(),
    sys::entryOptsCtx<"varfun", 2u, static_cast<VarfunFn>(&varfun)>(),
    sys::entryOptsCtx<"rowfun", 2u, static_cast<RowfunFn>(&rowfun)>(),
};

constexpr BuiltinEntry kTableNsOnlyEntries[] = {
    sys::entryOpts<"categories", 1u, static_cast<CategoriesFn>(&categories)>(),
    sys::entry<"head", &head, 1u>(),
    sys::entry<"tail", &tail, 1u>(),
    sys::entryMultiOpts<"sortrows", 1u, 2u, static_cast<SortrowsFn>(&sortrows)>(),
    sys::entryMultiOpts<"topkrows", 2u, 2u, static_cast<TopkrowsFn>(&topkrows)>(),
    sys::entryMultiOpts<"join", 2u, 2u, static_cast<JoinFn>(&join)>(),
};

constexpr BuiltinEntry kCategoricalStaticEntries[] = {
    sys::entryOpts<"empty", 0u, &categoricalEmpty>(),
};

constexpr HelpItem kTableHelp[] = {
    {"table", "table(var1, var2, ...)", "Construct tabular container"},
    {"timetable", "timetable(rowTimes, var1, ...)", "Time-indexed tabular container"},
    {"categorical", "categorical(A)", "Categorical array"},
    {"innerjoin", "innerjoin(A, B)", "Inner join of two tables"},
    {"outerjoin", "outerjoin(A, B)", "Outer join of two tables"},
    {"stack", "stack(T, vars)", "Stack table columns into indicator/value variables"},
    {"unstack", "unstack(T, dvar, ivar)", "Unstack rows into separate table columns"},
    {"varfun", "varfun(@fn, T)", "Apply function to table variables"},
    {"rowfun", "rowfun(@fn, T)", "Apply function to table rows"},
};

} // namespace

void install(PluginContext &ctx)
{
    ctx.registerFunctions("table", keel::ArrayRef<BuiltinEntry>(kTableEntries));
    ctx.registerFunctions("table", keel::ArrayRef<BuiltinEntry>(kTableNsOnlyEntries));
    ctx.registerFunctions("categorical", keel::ArrayRef<BuiltinEntry>(kCategoricalStaticEntries));
    ctx.registerFunctions("", keel::ArrayRef<BuiltinEntry>(kTableEntries));
    detail::registerTableClasses(ctx);
    ctx.registerHelpTopic("table", "Tables, timetables, joins, and categorical arrays.",
                          false, keel::ArrayRef<HelpItem>(kTableHelp));
}

} // namespace numkit::table

#if !defined(NUMKIT_TABLE_STATIC)
extern "C" NUMKIT_PLUGIN_EXPORT keel::u32 numkit_plugin_abi_version() noexcept
{
    return NUMKIT_PLUGIN_ABI_VERSION;
}

extern "C" NUMKIT_PLUGIN_EXPORT bool numkit_plugin_init(numkit::PluginContext &ctx)
{
    if (ctx.abiVersion() != NUMKIT_PLUGIN_ABI_VERSION) {
        return false;
    }
    numkit::table::install(ctx);
    return true;
}
#endif
