// tests/cpp_api_test.cpp
//
// Engine-free C++20 Value library and LitePluginContext tests for <numkit/table.hpp>.

#include <numkit/sys/lite_context.hpp>
#include <numkit/table.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/table_payload.hpp>
#include <numkit/value/tensor_ops.hpp>
#include <numkit/value/fn_handle.hpp>
#include <numkit/value/object.hpp>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/string_ops.hpp>
#include <numkit/value/coercions.hpp>

#include <keel/array.h>
#include <keel/memory.h>
#include <keel/string.h>

#include <gtest/gtest.h>

namespace tbl = numkit::table;
using numkit::Value;

namespace {

Value makeColVec(std::initializer_list<keel::f64> vals)
{
    Value v = Value::matrix(vals.size(), 1u);
    keel::usize i = 0u;
    for (keel::f64 x : vals)
        v.dataMut<keel::f64>()[i++] = x;
    return v;
}

Value makeStrCol(std::initializer_list<const char *> vals)
{
    Value v = numkit::strings::array(vals.size(), 1u);
    keel::usize i = 0u;
    for (const char *s : vals)
        numkit::strings::elemSet(v, i++, s);
    return v;
}

Value makeCellNames(std::initializer_list<const char *> names)
{
    Value c = numkit::cells::create(1u, names.size());
    keel::usize i = 0u;
    for (const char *s : names)
        numkit::cells::atMut(c, i++) = Value::fromString(s);
    return c;
}

Value makeSampleTable()
{
    Value args[4] = {
        makeColVec({10.0, 20.0, 30.0}),
        makeStrCol({"b", "a", "c"}),
        Value::fromString("VariableNames"),
        makeCellNames({"Score", "Tag"}),
    };
    return tbl::makeTable(keel::ArrayRef<Value>(args, 4u));
}

void fnDoubleSum(keel::ArrayRef<Value> args, keel::usize,
                 keel::MutArrayRef<Value> outs, numkit::CallContext &ctx)
{
    keel::f64 s = 0.0;
    if (!args.empty() && args[0].isNumeric()) {
        keel::ArenaTemp scratch = keel::get_scratch();
        const auto v = numkit::coerce::viewDouble(args[0], scratch);
        for (keel::f64 x : v)
            s += x;
    }
    if (!outs.empty())
        outs[0] = Value::scalar(s, ctx.engine ? ctx.engine->allocator() : nullptr);
}

void fnRowAdd(keel::ArrayRef<Value> args, keel::usize,
              keel::MutArrayRef<Value> outs, numkit::CallContext &ctx)
{
    const keel::f64 a = args.size() >= 1u ? args[0].toScalar() : 0.0;
    const keel::f64 b = args.size() >= 2u ? args[1].toScalar() : 0.0;
    if (!outs.empty())
        outs[0] = Value::scalar(a + b, ctx.engine ? ctx.engine->allocator() : nullptr);
}

} // namespace

TEST(TableCppApiTest, ConstructPredicatesAndConversions)
{
    const Value t = makeSampleTable();
    EXPECT_TRUE(tbl::istable(t).toBool());
    EXPECT_FALSE(tbl::istimetable(t).toBool());
    EXPECT_TRUE(tbl::istabular(t).toBool());
    EXPECT_FALSE(tbl::iscategorical(t).toBool());
    EXPECT_FALSE(tbl::iscategorical(Value::scalar(1.0)).toBool());
    EXPECT_DOUBLE_EQ(tbl::height(t).toScalar(), 3.0);
    EXPECT_DOUBLE_EQ(tbl::width(t).toScalar(), 2.0);

    Value mat = Value::matrix(2u, 2u);
    mat.dataMut<keel::f64>()[0] = 1.0;
    mat.dataMut<keel::f64>()[1] = 2.0;
    mat.dataMut<keel::f64>()[2] = 3.0;
    mat.dataMut<keel::f64>()[3] = 4.0;
    Value opts[2] = {Value::fromString("VariableNames"), makeCellNames({"A", "B"})};
    const Value ta = tbl::array2table(mat, keel::ArrayRef<Value>(opts, 2u));
    const Value back = tbl::table2array(ta);
    EXPECT_EQ(back.dims().rows(), 2u);
    EXPECT_EQ(back.dims().cols(), 2u);
    EXPECT_DOUBLE_EQ(back.data<keel::f64>()[3], 4.0);

    const Value cell = tbl::table2cell(t);
    EXPECT_EQ(cell.dims().rows(), 3u);
    EXPECT_EQ(cell.dims().cols(), 2u);
    const Value tc = tbl::cell2table(cell);
    EXPECT_DOUBLE_EQ(tbl::height(tc).toScalar(), 3.0);

    const Value st = tbl::table2struct(t);
    EXPECT_TRUE(numkit::structs::isArray(st));
    EXPECT_EQ(st.numel(), 3u);
    const Value ts = tbl::struct2table(st);
    EXPECT_DOUBLE_EQ(tbl::height(ts).toScalar(), 3.0);
    EXPECT_DOUBLE_EQ(tbl::width(ts).toScalar(), 2.0);
}

TEST(TableCppApiTest, VarManipulationsAndSortHeadTail)
{
    const Value t = makeSampleTable();
    Value addOpts[2] = {Value::fromString("NewVariableNames"), makeCellNames({"Weight"})};
    const Value t2 = tbl::addvars(t, makeColVec({1.0, 2.0, 3.0}), keel::ArrayRef<Value>(addOpts, 2u));
    EXPECT_DOUBLE_EQ(tbl::width(t2).toScalar(), 3.0);

    const Value t3 = tbl::movevars(t2, Value::fromString("Weight"), Value::fromString("Before"), Value::fromString("Score"));
    const auto *p3 = numkit::tablePayloadConst(t3);
    ASSERT_NE(p3, nullptr);
    EXPECT_EQ(p3->varNames[0], "Weight");

    const Value t4 = tbl::renamevars(t3, Value::fromString("Weight"), Value::fromString("W"));
    EXPECT_EQ(numkit::tablePayloadConst(t4)->varNames[0], "W");

    const Value t5 = tbl::removevars(t4, Value::fromString("Tag"));
    EXPECT_DOUBLE_EQ(tbl::width(t5).toScalar(), 2.0);

    const auto [sorted, idx] = tbl::sortrows<2u>(t, {});
    EXPECT_DOUBLE_EQ(idx.data<keel::f64>()[0], 1.0);
    const Value h = tbl::head(t, Value::scalar(2.0));
    EXPECT_DOUBLE_EQ(tbl::height(h).toScalar(), 2.0);
    const Value tl = tbl::tail(t, Value::scalar(1.0));
    EXPECT_DOUBLE_EQ(tbl::height(tl).toScalar(), 1.0);

    const auto [top, topIdx] = tbl::topkrows<2u>(t, Value::scalar(2.0));
    EXPECT_DOUBLE_EQ(tbl::height(top).toScalar(), 2.0);
    EXPECT_DOUBLE_EQ(topIdx.data<keel::f64>()[0], 3.0);
}

TEST(TableCppApiTest, JoinsStackUnstackAndCategorical)
{
    Value lArgs[4] = {makeColVec({1.0, 2.0, 3.0}), makeColVec({10.0, 20.0, 30.0}),
                      Value::fromString("VariableNames"), makeCellNames({"ID", "ValL"})};
    Value rArgs[4] = {makeColVec({2.0, 3.0, 4.0}), makeColVec({200.0, 300.0, 400.0}),
                      Value::fromString("VariableNames"), makeCellNames({"ID", "ValR"})};
    const Value L = tbl::makeTable(keel::ArrayRef<Value>(lArgs, 4u));
    const Value R = tbl::makeTable(keel::ArrayRef<Value>(rArgs, 4u));

    const auto [ij, ia, ib] = tbl::innerjoin<3u>(L, R);
    EXPECT_DOUBLE_EQ(tbl::height(ij).toScalar(), 2.0);
    EXPECT_DOUBLE_EQ(ia.data<keel::f64>()[0], 2.0);
    EXPECT_DOUBLE_EQ(ib.data<keel::f64>()[0], 1.0);

    Value ojOpts[2] = {Value::fromString("MergeKeys"), Value::logicalScalar(true)};
    const auto [oj, oia, oib] = tbl::outerjoin<3u>(L, R, keel::ArrayRef<Value>(ojOpts, 2u));
    EXPECT_DOUBLE_EQ(tbl::height(oj).toScalar(), 4.0);
    EXPECT_DOUBLE_EQ(oia.data<keel::f64>()[3], 0.0);
    EXPECT_DOUBLE_EQ(oib.data<keel::f64>()[0], 0.0);

    Value wArgs[4] = {makeStrCol({"x", "y"}), makeColVec({1.0, 2.0}), Value::fromString("VariableNames"), makeCellNames({"Key", "A"})};
    const Value W0 = tbl::makeTable(keel::ArrayRef<Value>(wArgs, 4u));
    Value bOpts[2] = {Value::fromString("NewVariableNames"), Value::fromString("B")};
    const Value W = tbl::addvars(W0, makeColVec({3.0, 4.0}), keel::ArrayRef<Value>(bOpts, 2u));
    const Value stacked = tbl::stack(W, makeCellNames({"A", "B"}));
    EXPECT_DOUBLE_EQ(tbl::height(stacked).toScalar(), 4.0);
    EXPECT_DOUBLE_EQ(tbl::width(stacked).toScalar(), 3.0);

    const Value unstacked = tbl::unstack(stacked, Value::fromString("Data"), Value::fromString("Data_Indicator"));
    EXPECT_DOUBLE_EQ(tbl::height(unstacked).toScalar(), 2.0);
    EXPECT_DOUBLE_EQ(tbl::width(unstacked).toScalar(), 3.0);

    Value catOpts[4] = {makeColVec({1.0, 2.0}), makeCellNames({"low", "high"}),
                        Value::fromString("Ordinal"), Value::logicalScalar(true)};
    const Value cats = tbl::categorical(makeColVec({2.0, 1.0, 99.0}), keel::ArrayRef<Value>(catOpts, 4u));
    EXPECT_TRUE(tbl::iscategorical(cats).toBool());
    EXPECT_TRUE(tbl::isordinal(cats).toBool());
    EXPECT_EQ(tbl::categories(cats).numel(), 2u);
    EXPECT_EQ(numkit::cells::at(tbl::categories(cats), 0u).toString(), "low");
    EXPECT_EQ(numkit::cells::at(tbl::categories(cats), 1u).toString(), "high");
    const Value cnt = tbl::countcats(cats);
    EXPECT_DOUBLE_EQ(cnt.data<keel::f64>()[0u], 1.0);
    EXPECT_DOUBLE_EQ(cnt.data<keel::f64>()[1u], 1.0);
    const Value undef = tbl::isundefined(cats);
    EXPECT_EQ(undef.logicalSpan().data()[0u], 0u);
    EXPECT_EQ(undef.logicalSpan().data()[2u], 1u);
}

TEST(TableCppApiTest, LitePluginContextIndexingAndVarfunRowfun)
{
    numkit::sys::LitePluginContext ctx;
    tbl::install(ctx);
    ctx.registerFunction("fnDoubleSum", &fnDoubleSum);
    ctx.registerFunction("fnRowAdd", &fnRowAdd);

    Value t;
    Value cArgs[4] = {makeColVec({1.0, 2.0}), makeColVec({3.0, 4.0}),
                      Value::fromString("VariableNames"), makeCellNames({"X", "Y"})};
    ctx.invoke("", "table", keel::ArrayRef<Value>(cArgs, 4u), 1u, keel::MutArrayRef<Value>(&t, 1u));
    EXPECT_TRUE(tbl::istable(t).toBool());

    Value hOut;
    Value hArgs[2] = {t, Value::scalar(1.0)};
    ctx.invoke("", "head", keel::ArrayRef<Value>(hArgs, 2u), 1u, keel::MutArrayRef<Value>(&hOut, 1u));
    EXPECT_DOUBLE_EQ(tbl::height(hOut).toScalar(), 1.0);

    const Value vf = tbl::varfun(numkit::fn_handle::create("fnDoubleSum"), t, {}, &ctx);
    const auto *vfp = numkit::tablePayloadConst(vf);
    ASSERT_NE(vfp, nullptr);
    EXPECT_DOUBLE_EQ(vfp->cols[0].toScalar(), 3.0);
    EXPECT_DOUBLE_EQ(vfp->cols[1].toScalar(), 7.0);

    Value rfOpts[2] = {Value::fromString("OutputFormat"), Value::fromString("uniform")};
    const Value rf = tbl::rowfun(numkit::fn_handle::create("fnRowAdd"), t, keel::ArrayRef<Value>(rfOpts, 2u), &ctx);
    EXPECT_EQ(rf.dims().rows(), 2u);
    EXPECT_DOUBLE_EQ(rf.data<keel::f64>()[0], 4.0);
    EXPECT_DOUBLE_EQ(rf.data<keel::f64>()[1], 6.0);

    const Value mv = tbl::mergevars(t, makeCellNames({"X", "Y"}));
    EXPECT_DOUBLE_EQ(tbl::width(mv).toScalar(), 1.0);
    const Value sv = tbl::splitvars(mv);
    EXPECT_DOUBLE_EQ(tbl::width(sv).toScalar(), 2.0);
}

TEST(TableCppApiTest, TimetableConstructionAndSync)
{
    struct SerialTimePayload final : numkit::NativePayload {
        keel::f64 t = 0.0;
        explicit SerialTimePayload(keel::f64 v) : t(v) {}
        keel::Arc<NativePayload> clone(keel::Allocator *alloc = nullptr) const override
        {
            auto *a = alloc ? alloc : keel::default_allocator();
            return keel::make_arc_in<SerialTimePayload>(a, t);
        }
        keel::f64 asDouble() const override { return t; }
        keel::Arc<NativePayload> fromScalarDouble(keel::f64 v, keel::Allocator *alloc = nullptr) const override
        {
            auto *a = alloc ? alloc : keel::default_allocator();
            return keel::make_arc_in<SerialTimePayload>(a, v);
        }
    };
    auto makeDtVec = [](std::initializer_list<keel::f64> sds) {
        keel::Array<Value> elems;
        for (keel::f64 d : sds) {
            auto st = keel::make_arc<numkit::ObjectState>();
            st->native = keel::make_arc<SerialTimePayload>(d);
            elems.push_back(numkit::objects::create("datetime", keel::move(st), false));
        }
        return numkit::vertcat(keel::ArrayRef<numkit::Value>(elems.data(), elems.size()));
    };

    Value args1[4] = {makeDtVec({738887.0, 738918.0}), makeColVec({10.0, 20.0}),
                      Value::fromString("VariableNames"), makeCellNames({"A"})};
    Value args2[4] = {makeDtVec({738918.0, 738946.0}), makeColVec({30.0, 40.0}),
                      Value::fromString("VariableNames"), makeCellNames({"B"})};
    const Value tt1 = tbl::makeTimetable(keel::ArrayRef<Value>(args1, 4u));
    const Value tt2 = tbl::makeTimetable(keel::ArrayRef<Value>(args2, 4u));
    EXPECT_TRUE(tbl::istimetable(tt1).toBool());
    EXPECT_FALSE(tbl::istable(tt1).toBool());
    EXPECT_TRUE(tbl::istabular(tt1).toBool());

    Value syncOpts[1] = {tt2};
    const Value synced = tbl::synchronize(tt1, keel::ArrayRef<Value>(syncOpts, 1u));
    EXPECT_TRUE(tbl::istimetable(synced).toBool());
    EXPECT_DOUBLE_EQ(tbl::height(synced).toScalar(), 3.0);
    EXPECT_DOUBLE_EQ(tbl::width(synced).toScalar(), 2.0);

    const Value rt = tbl::retime(tt1, Value::fromString("quarterly"), Value::fromString("mean"));
    EXPECT_TRUE(tbl::istimetable(rt).toBool());
    EXPECT_DOUBLE_EQ(tbl::height(rt).toScalar(), 1.0);
    EXPECT_DOUBLE_EQ(numkit::tablePayloadConst(rt)->cols[0].toScalar(), 15.0);
}
