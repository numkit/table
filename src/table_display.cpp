// src/table_display.cpp
//
// Table cell formatting, cross-type row comparison, and text display rendering.
#include "table_internal.hpp"

#include <keel/arena.h>
#include <keel/format.h>
#include <keel/math.h>
#include <numkit/value/object.hpp>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/string_ops.hpp>

namespace numkit::table::detail {

keel::String formatTableCell(const Value &col, keel::usize row)
{
    const keel::usize nr = col.dims().rows();
    const keel::usize nc = col.dims().cols();
    if (nc == 0u || row >= nr)
        return keel::String::from("[]");
    if (col.isCell()) {
        if (nc > 1u)
            return keel::format("{1x{} cell}", nc);
        const Value &el = numkit::cells::at(col, row);
        if (el.isChar())
            return keel::format("'{}'", el.toString());
        if (el.isString() && el.numel() == 1u)
            return keel::format("\"{}\"", numkit::strings::elem(el, 0u));
        if (el.isScalar() && (el.isNumeric() || el.isLogical())) {
            if (el.isLogical())
                return keel::String::from(el.toBool() ? "true" : "false");
            return keel::format("%g", el.toScalar());
        }
        return keel::format("[{}x{} {}]", el.dims().rows(), el.dims().cols(), mtypeName(el.type()));
    }
    if (col.isString()) {
        if (nc == 1u)
            return keel::format("\"{}\"", numkit::strings::elem(col, row));
        return keel::format("{}-D string", nc);
    }
    if (col.isChar()) {
        keel::String s;
        s.reserve(nc + 2u);
        s.push_back('\'');
        const keel::ArrayRef<char> cd = col.span<char>();
        for (keel::usize j = 0u; j < nc; ++j)
            s.push_back(cd[row + j * nr]);
        s.push_back('\'');
        return s;
    }
    if (col.isLogical()) {
        if (nc == 1u)
            return keel::String::from(col.logicalSpan().data()[row] ? "true" : "false");
        keel::String os;
        for (keel::usize j = 0u; j < nc; ++j) {
            if (j > 0u) os.append("  ");
            os.append(col.logicalSpan().data()[row + j * nr] ? "true" : "false");
        }
        return os;
    }
    if (col.isNumeric()) {
        keel::ArenaTemp scratch = keel::get_scratch();
        const auto cv = numkit::coerce::viewDouble(col, scratch);
        keel::String os;
        for (keel::usize j = 0u; j < nc; ++j) {
            if (j > 0u) os.append("  ");
            keel::f64 d = cv[row + j * nr];
            if (keel::is_nan(d)) os.append("NaN");
            else if (keel::is_inf(d)) os.append(d < 0 ? "-Inf" : "Inf");
            else {
                if (d == 0.0) d = 0.0;
                keel::format_into(os, "%g", d);
            }
        }
        return os;
    }
    if (col.isObject())
        return keel::format("<{}>", numkit::objects::classNameRef(col));
    return keel::format("<{}>", mtypeName(col.type()));
}

keel::i32 compareColumnRows(const Value &col, keel::usize r1, keel::usize r2)
{
    if (col.isNumeric() || col.isLogical()) {
        keel::ArenaTemp scratch = keel::get_scratch();
        const auto cv = numkit::coerce::viewDouble(col, scratch);
        const keel::f64 a = cv[r1];
        const keel::f64 b = cv[r2];
        if (keel::is_nan(a) && keel::is_nan(b)) return 0;
        if (keel::is_nan(a)) return 1;
        if (keel::is_nan(b)) return -1;
        return (a < b) ? -1 : (a > b ? 1 : 0);
    }
    if (col.isString()) {
        keel::String a = numkit::strings::elem(col, r1);
        keel::String b = numkit::strings::elem(col, r2);
        return a.as_ref() < b.as_ref() ? -1 : (a.as_ref() > b.as_ref() ? 1 : 0);
    }
    if (col.isCell()) {
        const Value &ca = numkit::cells::at(col, r1);
        const Value &cb = numkit::cells::at(col, r2);
        if (ca.isText() && cb.isText()) {
            keel::String a = ca.toString();
            keel::String b = cb.toString();
            return a.as_ref() < b.as_ref() ? -1 : (a.as_ref() > b.as_ref() ? 1 : 0);
        }
        if ((ca.isNumeric() || ca.isLogical()) && (cb.isNumeric() || cb.isLogical())) {
            const keel::f64 a = ca.toScalar();
            const keel::f64 b = cb.toScalar();
            return (a < b) ? -1 : (a > b ? 1 : 0);
        }
    }
    if (col.isObject()) {
        const auto *s1 = numkit::objects::stateAt(col, r1);
        const auto *s2 = numkit::objects::stateAt(col, r2);
        if (s1 && s1->native && s2 && s2->native) {
            try {
                const keel::f64 a = s1->native->asDouble();
                const keel::f64 b = s2->native->asDouble();
                if (keel::is_nan(a) && keel::is_nan(b)) return 0;
                if (keel::is_nan(a)) return 1;
                if (keel::is_nan(b)) return -1;
                return (keel::abs(a - b) <= 1e-12) ? 0 : ((a < b) ? -1 : 1);
            } catch (...) {}
        }
    }
    keel::String sa = formatTableCell(col, r1);
    keel::String sb = formatTableCell(col, r2);
    return sa < sb ? -1 : (sa > sb ? 1 : 0);
}

keel::String renderTableDisp(const Value &self)
{
    const TablePayload *p = tableCst(self);
    if (!p)
        return keel::String::from("  empty table\n");
    keel::String os;
    keel::format_into(os, "  {}x{} {}\n", p->nrows, p->width(), p->isTimetable ? "timetable" : "table");
    if (p->nrows == 0u || p->width() == 0u)
        return os;

    auto appendRight = [](keel::String &dst, keel::StringRef text, keel::usize width) {
        for (keel::usize pad = text.size(); pad < width; ++pad)
            dst.push_back(' ');
        dst.append(text);
    };
    auto appendRepeat = [](keel::String &dst, char ch, keel::usize count) {
        for (keel::usize k = 0u; k < count; ++k)
            dst.push_back(ch);
    };

    const keel::usize ncols = p->width();
    const bool hasRowNames = !p->rowNames.empty();
    keel::usize rowNameWidth = 0u;
    if (hasRowNames) {
        for (const auto &rn : p->rowNames)
            rowNameWidth = keel::max(rowNameWidth, rn.size());
    }

    keel::Array<keel::usize> colWidths;
    colWidths.resize(ncols);
    keel::Array<keel::Array<keel::String>> cells;
    cells.reserve(p->nrows);
    for (keel::usize i = 0u; i < p->nrows; ++i) {
        keel::Array<keel::String> row;
        row.resize(ncols);
        cells.push_back(keel::move(row));
    }
    for (keel::usize j = 0u; j < ncols; ++j) {
        colWidths[j] = keel::max<keel::usize>(4u, p->varNames[j].size());
        for (keel::usize i = 0u; i < p->nrows; ++i) {
            cells[i][j] = formatTableCell(p->cols[j], i);
            colWidths[j] = keel::max(colWidths[j], cells[i][j].size());
        }
    }

    auto writePrefix = [&](keel::StringRef rn) {
        os.append("    ");
        if (hasRowNames) {
            appendRight(os, rn, rowNameWidth);
            os.append("  ");
        }
    };

    os.push_back('\n');
    writePrefix(" ");
    for (keel::usize j = 0u; j < ncols; ++j) {
        if (j > 0u) os.append("    ");
        appendRight(os, p->varNames[j].as_ref(), colWidths[j]);
    }
    os.push_back('\n');

    writePrefix(" ");
    for (keel::usize j = 0u; j < ncols; ++j) {
        if (j > 0u) os.append("    ");
        appendRepeat(os, '_', colWidths[j]);
    }
    os.append("\n\n");

    for (keel::usize i = 0u; i < p->nrows; ++i) {
        writePrefix(hasRowNames ? p->rowNames[i].as_ref() : keel::StringRef{});
        for (keel::usize j = 0u; j < ncols; ++j) {
            if (j > 0u) os.append("    ");
            appendRight(os, cells[i][j].as_ref(), colWidths[j]);
        }
        os.push_back('\n');
    }
    return os;
}

} // namespace numkit::table::detail
