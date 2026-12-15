/// @file table.hpp
/// @defgroup group_table Tabular Containers, Timetable Resampling, and Categorical Arrays
/// @brief Engine-free `table` and `timetable` containers, indexing, conversions, joins, reshaping, and variable operations.
#pragma once

#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>

#include <numkit/value/value.hpp>
#include <numkit/value/value_out.hpp>

#ifndef NUMKIT_TABLE_API
#  if defined(_WIN32) || defined(__CYGWIN__)
#    if defined(NUMKIT_TABLE_EXPORTS)
#      define NUMKIT_TABLE_API __declspec(dllexport)
#    elif defined(NUMKIT_TABLE_STATIC)
#      define NUMKIT_TABLE_API
#    else
#      define NUMKIT_TABLE_API __declspec(dllimport)
#    endif
#  else
#    if defined(__GNUC__) && __GNUC__ >= 4
#      define NUMKIT_TABLE_API __attribute__((visibility("default")))
#    else
#      define NUMKIT_TABLE_API
#    endif
#  endif
#endif

namespace numkit {
class PluginContext;
} // namespace numkit

namespace numkit::table {

/// @addtogroup group_table
/// @{

/// @brief Register the `table` and `timetable` classes and all tabular builtins into \p ctx.
/// @param ctx  Target plugin context receiving the tabular classes and functions.
NUMKIT_TABLE_API void install(PluginContext &ctx);

// ── Construction ──────────────────────────────────────────────────────────────

/// @brief Construct a `table` from column arrays or `'Size'`/`'VariableTypes'` Name-Value pairs.
/// @param args  Column values and/or Name-Value options (`'Size'`, `'VariableTypes'`, `'VariableNames'`, `'RowNames'`, `'DimensionNames'`, `'VariableUnits'`, `'VariableDescriptions'`).
/// @param ctx   Optional plugin context used for caller workspace variable-name inference (`nullptr` skips inference).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Constructed `table` Value.
[[nodiscard]] NUMKIT_TABLE_API Value makeTable(
    keel::ArrayRef<Value> args = {},
    PluginContext *ctx = nullptr,
    keel::Allocator *mr = nullptr);

/// @brief Construct a `timetable` from row times and column arrays or Name-Value options.
/// @param args  Leading `datetime`/`duration` vector (or `'RowTimes'` Name-Value option), column values, and metadata options.
/// @param ctx   Optional plugin context used for caller workspace variable-name inference (`nullptr` skips inference).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Constructed `timetable` Value.
[[nodiscard]] NUMKIT_TABLE_API Value makeTimetable(
    keel::ArrayRef<Value> args = {},
    PluginContext *ctx = nullptr,
    keel::Allocator *mr = nullptr);

// ── Predicates & Dimensions ───────────────────────────────────────────────────

/// @brief Test whether \p x is a `table` (returns `false` for `timetable`).
/// @param x   Input Value to inspect.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Logical scalar Value.
[[nodiscard]] NUMKIT_TABLE_API Value istable(
    const Value &x,
    keel::Allocator *mr = nullptr);

/// @brief Test whether \p x is a `timetable`.
/// @param x   Input Value to inspect.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Logical scalar Value.
[[nodiscard]] NUMKIT_TABLE_API Value istimetable(
    const Value &x,
    keel::Allocator *mr = nullptr);

/// @brief Test whether \p x is a `table` or `timetable`.
/// @param x   Input Value to inspect.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Logical scalar Value.
[[nodiscard]] NUMKIT_TABLE_API Value istabular(
    const Value &x,
    keel::Allocator *mr = nullptr);

/// @brief Test whether \p x is a `categorical` object.
/// @param x   Input Value to inspect.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Logical scalar Value.
[[nodiscard]] NUMKIT_TABLE_API Value iscategorical(
    const Value &x,
    keel::Allocator *mr = nullptr);

/// @brief Return the number of rows of a tabular container or array (`h = height(T)`).
/// @param t   Input table, timetable, or array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Scalar double row count.
[[nodiscard]] NUMKIT_TABLE_API Value height(
    const Value &t,
    keel::Allocator *mr = nullptr);

/// @brief Return the number of variables/columns of a tabular container or array (`w = width(T)`).
/// @param t   Input table, timetable, or array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Scalar double column/variable count.
[[nodiscard]] NUMKIT_TABLE_API Value width(
    const Value &t,
    keel::Allocator *mr = nullptr);

// ── Conversions & Categorical ─────────────────────────────────────────────────

/// @brief Convert a homogeneous `table` to an array (`A = table2array(T)`).
/// @param t   Input `table` or `timetable`.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Concatenated array of table variables.
[[nodiscard]] NUMKIT_TABLE_API Value table2array(
    const Value &t,
    keel::Allocator *mr = nullptr);

/// @brief Convert a 2-D array to a `table` (`T = array2table(A, ...)`).
/// @param a     2-D numeric, logical, string, or cell array.
/// @param opts  Optional Name-Value pairs (`'VariableNames'`, `'RowNames'`, `'DimensionNames'`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Constructed `table` Value.
[[nodiscard]] NUMKIT_TABLE_API Value array2table(
    const Value &a,
    keel::ArrayRef<Value> opts = {},
    keel::Allocator *mr = nullptr);

/// @brief Convert a 2-D cell array to a `table` (`T = cell2table(C, ...)`).
/// @param c     2-D cell array.
/// @param opts  Optional Name-Value pairs (`'VariableNames'`, `'RowNames'`, `'DimensionNames'`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Constructed `table` Value.
[[nodiscard]] NUMKIT_TABLE_API Value cell2table(
    const Value &c,
    keel::ArrayRef<Value> opts = {},
    keel::Allocator *mr = nullptr);

/// @brief Convert a `table` to a 2-D cell array (`C = table2cell(T)`).
/// @param t   Input `table` or `timetable`.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    2-D cell array of height(T) x width(T).
[[nodiscard]] NUMKIT_TABLE_API Value table2cell(
    const Value &t,
    keel::Allocator *mr = nullptr);

/// @brief Convert a scalar struct or struct array to a `table` (`T = struct2table(S, ...)`).
/// @param s     Scalar struct or struct array.
/// @param opts  Optional Name-Value pairs (`'AsArray'`, `'RowNames'`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Constructed `table` Value.
[[nodiscard]] NUMKIT_TABLE_API Value struct2table(
    const Value &s,
    keel::ArrayRef<Value> opts = {},
    keel::Allocator *mr = nullptr);

/// @brief Convert a `table` to a struct array or scalar struct (`S = table2struct(T, ...)`).
/// @param t     Input `table` or `timetable`.
/// @param opts  Optional Name-Value pairs (`'ToScalar'`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Struct or struct array Value.
[[nodiscard]] NUMKIT_TABLE_API Value table2struct(
    const Value &t,
    keel::ArrayRef<Value> opts = {},
    keel::Allocator *mr = nullptr);

/// @brief Construct a categorical array (`C = categorical(A[, valueset, catnames, Name, Value])`).
/// @param a     Input numeric, logical, char, string, cell, or categorical array.
/// @param opts  Optional `valueset`, `catnames`, and Name-Value options (`'Ordinal'`, `'Protected'`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Constructed `categorical` object array.
[[nodiscard]] NUMKIT_TABLE_API Value categorical(
    const Value &a,
    keel::ArrayRef<Value> opts = {},
    keel::Allocator *mr = nullptr);

/// @brief Test whether a `categorical` array is ordinal (`TF = isordinal(C)`).
/// @param c   Input `categorical` array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Logical scalar Value.
[[nodiscard]] NUMKIT_TABLE_API Value isordinal(
    const Value &c = Value(),
    keel::Allocator *mr = nullptr);

/// @brief Test whether a `categorical` array is protected (`isprotected(C)`).
/// @param c   Input `categorical` array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Logical scalar `true` if \p c is protected.
[[nodiscard]] NUMKIT_TABLE_API Value isprotected(const Value &c, keel::Allocator *mr = nullptr);

/// @brief Return category names defined in a `categorical` array (`cats = categories(C[, 'OutputType', type])`).
/// @param c   Input `categorical` array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Column cell array of category character vectors.
[[nodiscard]] NUMKIT_TABLE_API Value categories(
    const Value &c,
    keel::Allocator *mr = nullptr);

/// @overload
/// @param c     Input `categorical` array.
/// @param opts  Optional Name-Value pair (`'OutputType'`, `'cellstr'` or `'string'`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Column cellstr or string array of category names.
[[nodiscard]] NUMKIT_TABLE_API Value categories(const Value &c, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr);

/// @brief Test whether category names exist in a `categorical` array (`iscategory(C, catnames)`).
/// @param c         Input `categorical` array.
/// @param catnames  Category name or text/cell array of candidate names.
/// @param mr        Memory resource for output allocation (`nullptr` for process default).
/// @return          Logical scalar or array matching \p catnames.
[[nodiscard]] NUMKIT_TABLE_API Value iscategory(const Value &c, const Value &catnames, keel::Allocator *mr = nullptr);

/// @brief Append or insert new categories into a `categorical` array (`addcats(C, newcats, ...)`).
/// @param c        Input `categorical` array.
/// @param newcats  New category name or text/cell list of unique names.
/// @param opts     Optional Name-Value options (`'Before'` or `'After'`).
/// @param mr       Memory resource for output allocation (`nullptr` for process default).
/// @return         Updated `categorical` array.
[[nodiscard]] NUMKIT_TABLE_API Value addcats(const Value &c, const Value &newcats, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Remove unused or specified categories from a `categorical` array (`removecats(C[, oldcats])`).
/// @param c        Input `categorical` array.
/// @param oldcats  Optional category names to remove (unset drops unused categories).
/// @param mr       Memory resource for output allocation (`nullptr` for process default).
/// @return         Updated `categorical` array.
[[nodiscard]] NUMKIT_TABLE_API Value removecats(const Value &c, const Value &oldcats = Value(), keel::Allocator *mr = nullptr);

/// @brief Rename all or a subset of categories (`renamecats(C, [old,] newnames)`).
/// @param c   Input `categorical` array.
/// @param a   Replacement names (2-arg) or old names to rename (3-arg).
/// @param b   Replacement names when \p a specifies old names (3-arg).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Updated `categorical` array.
[[nodiscard]] NUMKIT_TABLE_API Value renamecats(const Value &c, const Value &a, const Value &b = Value(), keel::Allocator *mr = nullptr);

/// @brief Reorder categories of a `categorical` array (`reordercats(C[, neworder])`).
/// @param c         Input `categorical` array.
/// @param neworder  Optional permutation of existing category names (unset sorts lexicographically).
/// @param mr        Memory resource for output allocation (`nullptr` for process default).
/// @return          Updated `categorical` array.
[[nodiscard]] NUMKIT_TABLE_API Value reordercats(const Value &c, const Value &neworder = Value(), keel::Allocator *mr = nullptr);

/// @brief Merge multiple categories into one category (`mergecats(C, oldcats[, newcat])`).
/// @param c        Input `categorical` array.
/// @param oldcats  Category names to merge.
/// @param newcat   Optional merged category name (defaults to `oldcats{1}`).
/// @param mr       Memory resource for output allocation (`nullptr` for process default).
/// @return         Updated `categorical` array.
[[nodiscard]] NUMKIT_TABLE_API Value mergecats(const Value &c, const Value &oldcats, const Value &newcat = Value(), keel::Allocator *mr = nullptr);

/// @brief Construct an empty `categorical` array of the specified dimensions (`categorical.empty(...)`).
/// @param args  Zero-length dimension specifiers (default `0 x 0`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Empty `categorical` array.
[[nodiscard]] NUMKIT_TABLE_API Value categoricalEmpty(keel::ArrayRef<Value> args = {}, keel::Allocator *mr = nullptr);

/// @brief Test which elements of a `categorical` array are undefined (`TF = isundefined(C)`).
/// @param c   Input `categorical` array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Logical array matching the shape of \p c.
[[nodiscard]] NUMKIT_TABLE_API Value isundefined(
    const Value &c,
    keel::Allocator *mr = nullptr);

/// @brief Count element occurrences per category along dimension \p dim (`N = countcats(C[, dim])`).
/// @param c    Input `categorical` array.
/// @param dim  Optional positive integer dimension index (defaults to first non-singleton dimension).
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Double array of category counts.
[[nodiscard]] NUMKIT_TABLE_API Value countcats(
    const Value &c,
    const Value &dim = Value(),
    keel::Allocator *mr = nullptr);

// ── Variable Manipulation ─────────────────────────────────────────────────────

/// @brief Add one or more variables to a `table` (`T2 = addvars(T, var1, ..., Name, Value)`).
/// @param t     Input `table` or `timetable`.
/// @param var1  First new column variable matching table height.
/// @param opts  Additional column variables and trailing Name-Value pairs (`'NewVariableNames'`, `'Before'`, `'After'`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Updated `table` Value.
[[nodiscard]] NUMKIT_TABLE_API Value addvars(
    const Value &t,
    const Value &var1,
    keel::ArrayRef<Value> opts = {},
    keel::Allocator *mr = nullptr);

/// @brief Remove variables from a `table` (`T2 = removevars(T, vars)`).
/// @param t     Input `table` or `timetable`.
/// @param vars  Variable names, numeric indices, or logical mask to remove.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Updated `table` Value.
[[nodiscard]] NUMKIT_TABLE_API Value removevars(
    const Value &t,
    const Value &vars,
    keel::Allocator *mr = nullptr);

/// @brief Rename variables in a `table` (`T2 = renamevars(T, vars, newNames)`).
/// @param t         Input `table` or `timetable`.
/// @param vars      Variable names or indices to rename.
/// @param newNames  Replacement variable names matching \p vars count.
/// @param mr        Memory resource for output allocation (`nullptr` for process default).
/// @return          Updated `table` Value.
[[nodiscard]] NUMKIT_TABLE_API Value renamevars(
    const Value &t,
    const Value &vars,
    const Value &newNames,
    keel::Allocator *mr = nullptr);

/// @brief Reorder variables in a `table` (`T2 = movevars(T, vars, location, anchor)`).
/// @param t         Input `table` or `timetable`.
/// @param vars      Variable names or indices to relocate.
/// @param location  Placement relative to \p anchor (`'Before'` or `'After'`).
/// @param anchor    Single anchor variable name or index.
/// @param mr        Memory resource for output allocation (`nullptr` for process default).
/// @return          Reordered `table` Value.
[[nodiscard]] NUMKIT_TABLE_API Value movevars(
    const Value &t,
    const Value &vars,
    const Value &location,
    const Value &anchor,
    keel::Allocator *mr = nullptr);

/// @brief Split multi-column variables into single-column variables (`T2 = splitvars(T[, vars, Name, Value])`).
/// @param t     Input `table` or `timetable`.
/// @param opts  Optional variable selector and Name-Value options (`'NewVariableNames'`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Updated `table` Value with split variables.
[[nodiscard]] NUMKIT_TABLE_API Value splitvars(
    const Value &t,
    keel::ArrayRef<Value> opts = {},
    keel::Allocator *mr = nullptr);

/// @brief Merge multiple variables into a single multi-column or cell variable (`T2 = mergevars(T, vars, ...)`).
/// @param t     Input `table` or `timetable`.
/// @param vars  Variable names or indices to merge.
/// @param opts  Optional Name-Value pairs (`'NewVariableName'`, `'MergeAsCell'`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Updated `table` Value with merged variable.
[[nodiscard]] NUMKIT_TABLE_API Value mergevars(
    const Value &t,
    const Value &vars,
    keel::ArrayRef<Value> opts = {},
    keel::Allocator *mr = nullptr);

// ── Row Slicing, Sorting, and Reshaping ───────────────────────────────────────

/// @brief Return the first \p k rows of a `table` or `timetable` (`H = head(T[, k])`).
/// @param t   Input `table` or `timetable`.
/// @param k   Optional number of leading rows (defaults to `8`).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Sliced `table` or `timetable` Value.
[[nodiscard]] NUMKIT_TABLE_API Value head(
    const Value &t,
    const Value &k = Value(),
    keel::Allocator *mr = nullptr);

/// @brief Return the last \p k rows of a `table` or `timetable` (`T2 = tail(T[, k])`).
/// @param t   Input `table` or `timetable`.
/// @param k   Optional number of trailing rows (defaults to `8`).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Sliced `table` or `timetable` Value.
[[nodiscard]] NUMKIT_TABLE_API Value tail(
    const Value &t,
    const Value &k = Value(),
    keel::Allocator *mr = nullptr);

/// @brief Sort rows of a `table` or `timetable` (`[B, idx] = sortrows(T[, vars[, direction]])`).
/// @param t     Input `table` or `timetable`.
/// @param opts  Optional sort variables (or `'RowNames'`) and sort direction(s) (`'ascend'`/`'descend'`).
/// @param outs  Output slice (`[B]` or `[B, idx]`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_TABLE_API void sortrows(
    const Value &t,
    keel::ArrayRef<Value> opts,
    keel::MutArrayRef<Value> outs,
    keel::Allocator *mr = nullptr);

/// @overload
/// @param t     Input `table` or `timetable`.
/// @param opts  Optional sort variables and direction(s).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Sorted `table` or `timetable` Value.
[[nodiscard]] inline Value sortrows(
    const Value &t,
    keel::ArrayRef<Value> opts = {},
    keel::Allocator *mr = nullptr)
{
    Value out;
    numkit::table::sortrows(t, opts, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

/// @brief Typed multi-output @ref sortrows returning `[B]` or `[B, idx]`.
/// @tparam N    Output arity in `[1, 2]`.
/// @param t     Input `table` or `timetable`.
/// @param opts  Optional sort variables and direction(s).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple `{B[, idx]}`.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> sortrows(
    const Value &t,
    keel::ArrayRef<Value> opts = {},
    keel::Allocator *mr = nullptr)
{
    Value buf[N];
    numkit::table::sortrows(t, opts, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

/// @brief Return the top \p k sorted rows of a `table` or `timetable` (`[B, idx] = topkrows(T, k[, vars[, direction]])`).
/// @param t     Input `table` or `timetable`.
/// @param k     Non-negative integer row count limit.
/// @param opts  Optional sort variables (or `'RowNames'`) and direction(s).
/// @param outs  Output slice (`[B]` or `[B, idx]`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_TABLE_API void topkrows(
    const Value &t,
    const Value &k,
    keel::ArrayRef<Value> opts,
    keel::MutArrayRef<Value> outs,
    keel::Allocator *mr = nullptr);

/// @overload
/// @param t     Input `table` or `timetable`.
/// @param k     Non-negative integer row count limit.
/// @param opts  Optional sort variables and direction(s).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Top-\p k `table` or `timetable` Value.
[[nodiscard]] inline Value topkrows(
    const Value &t,
    const Value &k,
    keel::ArrayRef<Value> opts = {},
    keel::Allocator *mr = nullptr)
{
    Value out;
    numkit::table::topkrows(t, k, opts, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

/// @brief Typed multi-output @ref topkrows returning `[B]` or `[B, idx]`.
/// @tparam N    Output arity in `[1, 2]`.
/// @param t     Input `table` or `timetable`.
/// @param k     Non-negative integer row count limit.
/// @param opts  Optional sort variables and direction(s).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple `{B[, idx]}`.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> topkrows(
    const Value &t,
    const Value &k,
    keel::ArrayRef<Value> opts = {},
    keel::Allocator *mr = nullptr)
{
    Value buf[N];
    numkit::table::topkrows(t, k, opts, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

/// @brief Stack multiple table variables into a single variable and indicator column (`[S, iT] = stack(T, vars, ...)`).
/// @param t     Input `table` or `timetable`.
/// @param vars  Variables to stack.
/// @param opts  Optional Name-Value pairs (`'NewDataVariableName'`, `'IndexVariableName'`, `'ConstantVariables'`).
/// @param outs  Output slice (`[S]` or `[S, iT]`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_TABLE_API void stack(
    const Value &t,
    const Value &vars,
    keel::ArrayRef<Value> opts,
    keel::MutArrayRef<Value> outs,
    keel::Allocator *mr = nullptr);

/// @overload
/// @param t     Input `table` or `timetable`.
/// @param vars  Variables to stack.
/// @param opts  Optional Name-Value pairs.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Stacked `table` Value.
[[nodiscard]] inline Value stack(
    const Value &t,
    const Value &vars,
    keel::ArrayRef<Value> opts = {},
    keel::Allocator *mr = nullptr)
{
    Value out;
    stack(t, vars, opts, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

/// @brief Typed multi-output @ref stack returning `[S]` or `[S, iT]`.
/// @tparam N    Output arity in `[1, 2]`.
/// @param t     Input `table` or `timetable`.
/// @param vars  Variables to stack.
/// @param opts  Optional Name-Value pairs.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple `{S[, iT]}`.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> stack(
    const Value &t,
    const Value &vars,
    keel::ArrayRef<Value> opts = {},
    keel::Allocator *mr = nullptr)
{
    Value buf[N];
    stack(t, vars, opts, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

/// @brief Unstack a data variable into separate variables using an indicator column (`[U, iS] = unstack(T, vars, ivar, ...)`).
/// @param t     Input `table` or `timetable`.
/// @param vars  Data variable(s) to unstack.
/// @param ivar  Indicator variable whose values name new columns.
/// @param opts  Optional Name-Value pairs (`'GroupingVariables'`, `'ConstantVariables'`).
/// @param outs  Output slice (`[U]` or `[U, iS]`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_TABLE_API void unstack(
    const Value &t,
    const Value &vars,
    const Value &ivar,
    keel::ArrayRef<Value> opts,
    keel::MutArrayRef<Value> outs,
    keel::Allocator *mr = nullptr);

/// @overload
/// @param t     Input `table` or `timetable`.
/// @param vars  Data variable(s) to unstack.
/// @param ivar  Indicator variable.
/// @param opts  Optional Name-Value pairs.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Unstacked `table` Value.
[[nodiscard]] inline Value unstack(
    const Value &t,
    const Value &vars,
    const Value &ivar,
    keel::ArrayRef<Value> opts = {},
    keel::Allocator *mr = nullptr)
{
    Value out;
    unstack(t, vars, ivar, opts, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

/// @brief Typed multi-output @ref unstack returning `[U]` or `[U, iS]`.
/// @tparam N    Output arity in `[1, 2]`.
/// @param t     Input `table` or `timetable`.
/// @param vars  Data variable(s) to unstack.
/// @param ivar  Indicator variable.
/// @param opts  Optional Name-Value pairs.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple `{U[, iS]}`.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> unstack(
    const Value &t,
    const Value &vars,
    const Value &ivar,
    keel::ArrayRef<Value> opts = {},
    keel::Allocator *mr = nullptr)
{
    Value buf[N];
    unstack(t, vars, ivar, opts, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

// ── Joins & Timetable Operations ──────────────────────────────────────────────

/// @brief Merge two tables by matching every left row to a key row in the right table (`[T, ib] = join(A, B, ...)`).
/// @param left   Left `table` or `timetable`.
/// @param right  Right `table` or `timetable`.
/// @param opts   Optional Name-Value pairs (`'Keys'`, `'LeftKeys'`, `'RightKeys'`).
/// @param outs   Output slice (`[T]` or `[T, ib]`).
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
NUMKIT_TABLE_API void join(
    const Value &left,
    const Value &right,
    keel::ArrayRef<Value> opts,
    keel::MutArrayRef<Value> outs,
    keel::Allocator *mr = nullptr);

/// @overload
/// @param left   Left `table` or `timetable`.
/// @param right  Right `table` or `timetable`.
/// @param opts   Optional Name-Value pairs.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Joined `table` or `timetable` Value.
[[nodiscard]] inline Value join(
    const Value &left,
    const Value &right,
    keel::ArrayRef<Value> opts = {},
    keel::Allocator *mr = nullptr)
{
    Value out;
    join(left, right, opts, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

/// @brief Typed multi-output @ref join returning `[T]` or `[T, ib]`.
/// @tparam N     Output arity in `[1, 2]`.
/// @param left   Left `table` or `timetable`.
/// @param right  Right `table` or `timetable`.
/// @param opts   Optional Name-Value pairs.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Structured tuple `{T[, ib]}`.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> join(
    const Value &left,
    const Value &right,
    keel::ArrayRef<Value> opts = {},
    keel::Allocator *mr = nullptr)
{
    Value buf[N];
    join(left, right, opts, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

/// @brief Inner join of two tables on shared or explicit keys (`[T, ia, ib] = innerjoin(A, B, ...)`).
/// @param left   Left `table` or `timetable`.
/// @param right  Right `table` or `timetable`.
/// @param opts   Optional Name-Value pairs (`'Keys'`, `'LeftKeys'`, `'RightKeys'`).
/// @param outs   Output slice (`[T]`, `[T, ia]`, or `[T, ia, ib]`).
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
NUMKIT_TABLE_API void innerjoin(
    const Value &left,
    const Value &right,
    keel::ArrayRef<Value> opts,
    keel::MutArrayRef<Value> outs,
    keel::Allocator *mr = nullptr);

/// @overload
/// @param left   Left `table` or `timetable`.
/// @param right  Right `table` or `timetable`.
/// @param opts   Optional Name-Value pairs.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Inner-joined `table` or `timetable` Value.
[[nodiscard]] inline Value innerjoin(
    const Value &left,
    const Value &right,
    keel::ArrayRef<Value> opts = {},
    keel::Allocator *mr = nullptr)
{
    Value out;
    innerjoin(left, right, opts, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

/// @brief Typed multi-output @ref innerjoin returning `[T]`, `[T, ia]`, or `[T, ia, ib]`.
/// @tparam N     Output arity in `[1, 3]`.
/// @param left   Left `table` or `timetable`.
/// @param right  Right `table` or `timetable`.
/// @param opts   Optional Name-Value pairs.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Structured tuple `{T[, ia[, ib]]}`.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> innerjoin(
    const Value &left,
    const Value &right,
    keel::ArrayRef<Value> opts = {},
    keel::Allocator *mr = nullptr)
{
    Value buf[N];
    innerjoin(left, right, opts, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

/// @brief Outer join of two tables (`[T, ia, ib] = outerjoin(A, B, ...)`).
/// @param left   Left `table` or `timetable`.
/// @param right  Right `table` or `timetable`.
/// @param opts   Optional Name-Value pairs (`'Keys'`, `'LeftKeys'`, `'RightKeys'`, `'MergeKeys'`, `'Type'`).
/// @param outs   Output slice (`[T]`, `[T, ia]`, or `[T, ia, ib]`).
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
NUMKIT_TABLE_API void outerjoin(
    const Value &left,
    const Value &right,
    keel::ArrayRef<Value> opts,
    keel::MutArrayRef<Value> outs,
    keel::Allocator *mr = nullptr);

/// @overload
/// @param left   Left `table` or `timetable`.
/// @param right  Right `table` or `timetable`.
/// @param opts   Optional Name-Value pairs.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Outer-joined `table` or `timetable` Value.
[[nodiscard]] inline Value outerjoin(
    const Value &left,
    const Value &right,
    keel::ArrayRef<Value> opts = {},
    keel::Allocator *mr = nullptr)
{
    Value out;
    outerjoin(left, right, opts, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

/// @brief Typed multi-output @ref outerjoin returning `[T]`, `[T, ia]`, or `[T, ia, ib]`.
/// @tparam N     Output arity in `[1, 3]`.
/// @param left   Left `table` or `timetable`.
/// @param right  Right `table` or `timetable`.
/// @param opts   Optional Name-Value pairs.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Structured tuple `{T[, ia[, ib]]}`.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> outerjoin(
    const Value &left,
    const Value &right,
    keel::ArrayRef<Value> opts = {},
    keel::Allocator *mr = nullptr)
{
    Value buf[N];
    outerjoin(left, right, opts, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

/// @brief Resample a `timetable` onto a coarser time basis (`TT2 = retime(TT, newTimeBasis[, method])`).
/// @param tt            Input `timetable`.
/// @param newTimeBasis  Target time basis (`'quarterly'`, `'yearly'`, `'annual'`).
/// @param method        Optional aggregation method (`'mean'`, `'sum'`, `'min'`, `'max'`, `'firstvalue'`, `'lastvalue'`).
/// @param opts          Optional trailing arguments.
/// @param mr            Memory resource for output allocation (`nullptr` for process default).
/// @return              Retimed `timetable` Value.
[[nodiscard]] NUMKIT_TABLE_API Value retime(
    const Value &tt,
    const Value &newTimeBasis,
    const Value &method = Value(),
    keel::ArrayRef<Value> opts = {},
    keel::Allocator *mr = nullptr);

/// @brief Synchronize two or more timetables onto a common row-time vector (`TT = synchronize(TT1, TT2, ...)`).
/// @param tt1   First `timetable`.
/// @param opts  Additional timetables and optional synchronization method (`'union'`, `'intersection'`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Synchronized `timetable` Value.
[[nodiscard]] NUMKIT_TABLE_API Value synchronize(
    const Value &tt1,
    keel::ArrayRef<Value> opts = {},
    keel::Allocator *mr = nullptr);

// ── Functional Application ────────────────────────────────────────────────────

/// @brief Apply a function to each selected variable of a `table` (`B = varfun(func, T, ...)`).
/// @param func  Function handle Value to invoke on each variable.
/// @param t     Input `table` or `timetable`.
/// @param opts  Optional Name-Value pairs (`'InputVariables'`, `'GroupingVariables'`, `'OutputFormat'`).
/// @param ctx   Plugin context used to evaluate \p func (`nullptr` throws `numkit:varfun:nullContext`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Resulting `table`, array, or cell array depending on `'OutputFormat'`.
[[nodiscard]] NUMKIT_TABLE_API Value varfun(
    const Value &func,
    const Value &t,
    keel::ArrayRef<Value> opts = {},
    PluginContext *ctx = nullptr,
    keel::Allocator *mr = nullptr);

/// @brief Apply a function to each row of a `table` (`B = rowfun(func, T, ...)`).
/// @param func  Function handle Value to invoke per row.
/// @param t     Input `table` or `timetable`.
/// @param opts  Optional Name-Value pairs (`'InputVariables'`, `'OutputFormat'`, `'OutputVariableNames'`).
/// @param ctx   Plugin context used to evaluate \p func (`nullptr` throws `numkit:rowfun:nullContext`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Resulting `table`, array, or cell array depending on `'OutputFormat'`.
[[nodiscard]] NUMKIT_TABLE_API Value rowfun(
    const Value &func,
    const Value &t,
    keel::ArrayRef<Value> opts = {},
    PluginContext *ctx = nullptr,
    keel::Allocator *mr = nullptr);

/// @}

} // namespace numkit::table
