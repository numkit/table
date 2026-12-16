// src/categorical_internal.hpp
//
// Private shared types and helpers for categorical translation units.
#pragma once

#include "table_internal.hpp"

#include <keel/array.h>
#include <keel/smart_ptr.h>
#include <keel/string.h>

#include <numkit/value/error.hpp>
#include <numkit/value/object.hpp>
#include <numkit/value/value.hpp>

namespace numkit::table::detail {

struct CatSchema
{
    keel::Array<keel::String> categories;
    bool isOrdinal = false;
    bool isProtected = false;

    explicit CatSchema(keel::Allocator *alloc) noexcept
        : categories(alloc)
    {}

    keel::i32 findCategory(keel::StringRef name) const noexcept
    {
        for (keel::usize i = 0u; i < categories.size(); ++i) {
            if (categories[i] == name)
                return keel::as<keel::i32>(i);
        }
        return -1;
    }
};

struct CatElemPayload final : NativePayload
{
    keel::Arc<CatSchema> schema;
    keel::u32 code = 0u; // 0 = <undefined>, 1..M = 1-based category index

    keel::Arc<NativePayload> clone(keel::Allocator *alloc = nullptr) const override
    {
        keel::Allocator *a = alloc ? alloc : keel::default_allocator();
        auto c = keel::make_arc_in<CatElemPayload>(a);
        c->schema = schema;
        c->code = code;
        return c;
    }

    keel::StringRef concreteClassName() const noexcept override
    {
        return "categorical";
    }

    keel::usize deepBytes() const noexcept override
    {
        return sizeof(keel::u32);
    }

    keel::String formatDisplay(keel::Allocator *alloc = nullptr) const override
    {
        keel::Allocator *a = alloc ? alloc : keel::default_allocator();
        if (schema && code > 0u && code <= schema->categories.size()) {
            return schema->categories[code - 1u].clone(a);
        }
        return keel::String::from("<undefined>", a);
    }
};

inline const CatElemPayload *catElem(const Value &v, keel::usize i) noexcept
{
    const auto *st = numkit::objects::stateAt(v, i);
    return (st && st->native) ? static_cast<const CatElemPayload *>(st->native.get()) : nullptr;
}

Value makeCategoricalArray(const Dims &d,
                           keel::Arc<CatSchema> schema,
                           const keel::Array<keel::u32> &codes,
                           keel::Allocator *mr);
const CatSchema *firstCatSchema(const Value &c) noexcept;
const CatSchema *requireCategorical(const Value &c, keel::StringRef fn);
Value categoricalToDouble(const Value &c, keel::Allocator *mr);
void attachCategoricalCleaningMethods(BuiltinClass &cls);

} // namespace numkit::table::detail
