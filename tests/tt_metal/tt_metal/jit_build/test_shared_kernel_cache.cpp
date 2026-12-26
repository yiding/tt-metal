// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Device-free (mock Blackhole) coverage for TT_METAL_SHARE_KERNEL_CACHE: checkouts with equal sources use each other's
// kernels, and a checkout never gets a kernel that isn't made from its own files.

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <unistd.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include <tt-metalium/host_api.hpp>
#include <tt-metalium/kernel_types.hpp>
#include <tt-metalium/tt_metal.hpp>

#include "impl/context/metal_context.hpp"
#include "impl/kernels/kernel.hpp"
#include "impl/program/program_impl.hpp"
#include "jit_build/build.hpp"
#include "jit_build/depend.hpp"
#include "llrt/rtoptions.hpp"
#include "mock_blackhole_fixture.hpp"

namespace tt::tt_metal {

namespace fs = std::filesystem;
using ::testing::HasSubstr;
using ::testing::Not;
using ::testing::UnorderedElementsAre;

// Two checkouts with the same files
class TwoCheckouts {
public:
    TwoCheckouts() {
        auto pattern = (fs::temp_directory_path() / "checkouts_XXXXXX").string();
        dir_ = fs::canonical(mkdtemp(pattern.data()));
        for (const auto& root : {a(), b()}) {
            write(
                root / kernel,
                "#include \"part.hpp\"\n#include \"../common/sum.hpp\"\nvoid kernel_main() { part(); }\n");
            write(root / "op/kernels/part.hpp", "#pragma once\ninline void part() {}\n");
            write(root / "op/common/sum.hpp", "#pragma once\n#include \"deep.hpp\"\n");
            write(root / "op/common/deep.hpp", "#pragma once\n");
        }
    }
    ~TwoCheckouts() { fs::remove_all(dir_); }

    static void write(const fs::path& path, const std::string& text) {
        fs::create_directories(path.parent_path());
        std::ofstream(path) << text;
    }

    fs::path a() const { return dir_ / "a"; }
    fs::path b() const { return dir_ / "b"; }

    const std::string kernel = "op/kernels/reader.cpp";

private:
    fs::path dir_;
};

class FindSourcesTest : public ::testing::Test, protected TwoCheckouts {
protected:
    jit_build::SourceTree find(const fs::path& root, const std::string& file = "op/kernels/reader.cpp") {
        return jit_build::find_sources(root, root / file, {(root / file).parent_path()});
    }

    static std::string record(const jit_build::SourceTree& tree, const std::vector<std::string>& files) {
        std::ostringstream out;
        jit_build::write_dependency_hashes({{"k.o", files}}, "/", "k.o", out, tree);
        EXPECT_TRUE(out.good());
        return out.str();
    }

    static bool up_to_date(const std::string& text, const fs::path& root) {
        jit_build::clear_file_hash_cache();
        std::istringstream in(text);
        return jit_build::dependencies_up_to_date(in, root);
    }
};

TEST_F(FindSourcesTest, FilesAreFoundThroughIncludes) {
    EXPECT_THAT(
        find(a()).files,
        UnorderedElementsAre(
            "op/kernels/reader.cpp", "op/kernels/part.hpp", "op/common/sum.hpp", "op/common/deep.hpp"));
    EXPECT_EQ(find(a()).hash, find(b()).hash);
    write(b() / "op/common/deep.hpp", "#pragma once\n\n");
    EXPECT_NE(find(a()).hash, find(b()).hash);
}

TEST_F(FindSourcesTest, AllThatAnIncludeCouldMeanCounts) {
    const auto before = find(b()).hash;
    // In the kernel's folder, for the #include in op/common/sum.hpp
    write(b() / "op/kernels/deep.hpp", "#pragma once\n");
    EXPECT_NE(find(b()).hash, before);

    write(
        a() / "k.cpp",
        "#if __has_include(<one.h>) || __has_include(<two.h>)\n#endif\n  #  include  <three.h>  // \"x\n");
    for (const char* name : {"one.h", "two.h", "three.h", "x"}) {
        write(a() / name, "");
    }
    EXPECT_THAT(find(a(), "k.cpp").files, UnorderedElementsAre("k.cpp", "one.h", "two.h", "three.h"));
}

TEST_F(FindSourcesTest, ModulesOfRust) {
    write(a() / "k.rs", "mod one; mod two;\n#[path = \"other/three.rs\"]\nmod x;\npub(crate) mod inline { }\n");
    write(a() / "one.rs", "mod four;\n");
    write(a() / "one/four.rs", "include!(\"five.in\");\n");
    write(a() / "one/five.in", "");
    write(a() / "two/mod.rs", "");
    write(a() / "other/three.rs", "");
    EXPECT_THAT(
        find(a(), "k.rs").files,
        UnorderedElementsAre("k.rs", "one.rs", "one/four.rs", "one/five.in", "two/mod.rs", "other/three.rs"));
}

TEST_F(FindSourcesTest, NothingIsSharedIfItCannotBeKnown) {
    write(a() / "k.cpp", "#include NAME\n");
    EXPECT_TRUE(find(a(), "k.cpp").root.empty());
    write(a() / "k.cpp", "#include \"part.hpp\"\n");
    write(a() / "part.hpp", "#include  NAME // \"y\"\n");
    EXPECT_TRUE(find(a(), "k.cpp").root.empty());
    EXPECT_TRUE(find(a(), "missing.cpp").root.empty());
    EXPECT_TRUE(jit_build::find_sources(a(), b() / kernel, {}).root.empty());
}

TEST_F(FindSourcesTest, RecordIsCheckedInTheCheckoutThatAsks) {
    const fs::path outside = a().parent_path() / "home/x.hpp";
    write(outside, "outside");
    const std::string text =
        record(find(a()), {(a() / kernel).string(), (a() / "op/kernels/../common/sum.hpp").string(), outside.string()});
    EXPECT_THAT(text, Not(HasSubstr(a().string())));
    EXPECT_THAT(text, HasSubstr("\"op/kernels/../common/sum.hpp\""));
    EXPECT_THAT(text, HasSubstr(outside.string()));
    EXPECT_TRUE(up_to_date(text, a()));
    EXPECT_TRUE(up_to_date(text, b()));

    write(b() / "op/common/sum.hpp", "changed");
    EXPECT_TRUE(up_to_date(text, a()));
    EXPECT_FALSE(up_to_date(text, b()));
    fs::remove(b() / "op/common/sum.hpp");
    EXPECT_FALSE(up_to_date(text, b()));
    EXPECT_TRUE(up_to_date(text, a()));
    write(outside, "changed outside");
    EXPECT_FALSE(up_to_date(text, a()));

    // A file of the checkout that isn't in the key: no record, so always compiled
    write(a() / "unknown.hpp", "");
    EXPECT_EQ(record(find(a()), {(a() / kernel).string(), (a() / "unknown.hpp").string()}), "");
    EXPECT_FALSE(up_to_date("", a()));
}

// In a run from TT_METAL_HOME nothing says whether a header is the checkout's or everybody's. Another checkout uses its
// own file or that of TT_METAL_HOME, so both have to be as they were.
TEST_F(FindSourcesTest, RecordOfARunFromHomeNeedsBothFiles) {
    auto tree = find(a());
    tree.is_home = true;
    for (const auto& root : {a(), b()}) {
        write(root / "hw/api.h", "api");
    }
    write(a() / "runtime/sfpi/sfpi.h", "sfpi");
    const std::string text =
        record(tree, {(a() / kernel).string(), (a() / "hw/api.h").string(), (a() / "runtime/sfpi/sfpi.h").string()});
    EXPECT_TRUE(up_to_date(text, a()));
    EXPECT_TRUE(up_to_date(text, b()));
    write(b() / "hw/api.h", "changed");
    EXPECT_TRUE(up_to_date(text, a()));
    EXPECT_FALSE(up_to_date(text, b()));
    write(b() / "hw/api.h", "api");
    EXPECT_TRUE(up_to_date(text, b()));
    write(a() / "hw/api.h", "changed");
    EXPECT_FALSE(up_to_date(text, b()));
}

class SharedKernelCacheFixture : public MockBlackholeMeshDispatchFixture, protected TwoCheckouts {
protected:
    struct Compiled {
        std::string name;  // with the hash
        fs::path elf;
        fs::file_time_type time;
        bool operator==(const Compiled&) const = default;
    };

    void SetUp() override {
        MockBlackholeMeshDispatchFixture::SetUp();
        cwd_ = fs::current_path();
        rtoptions().set_share_kernel_cache(true);
    }
    void TearDown() override {
        rtoptions().set_share_kernel_cache(false);
        fs::current_path(cwd_);
        jit_build_cache_clear();
        MockBlackholeMeshDispatchFixture::TearDown();
    }

    static llrt::RunTimeOptions& rtoptions() { return MetalContext::instance().rtoptions(); }

    // Compiles the kernel as a new process in `root` would: only what is on disk counts.
    Compiled compile(const fs::path& root, const DataMovementConfig& config = {}, const std::string& file = "") {
        fs::current_path(root);
        jit_build_cache_clear();
        distributed::MeshDevice* device = devices_.at(0).get();
        Program program = CreateProgram(*device);
        const KernelHandle handle = CreateKernel(program, file.empty() ? kernel : file, CoreCoord{0, 0}, config);
        program.impl().compile(device);
        const auto k = program.impl().get_kernel(handle);
        const fs::path elf =
            kernel_build_state(*k, k->get_kernel_processor_type(0)).get_target_out_path(k->get_full_kernel_name());
        return {k->get_full_kernel_name(), elf, fs::last_write_time(elf)};
    }

private:
    fs::path cwd_;
};

TEST_F(SharedKernelCacheFixture, SwitchIsReadFromTheEnvironment) {
    const auto read = [](const char* value) {
        setenv("TT_METAL_SHARE_KERNEL_CACHE", value, 1);
        const llrt::RunTimeOptions options;
        unsetenv("TT_METAL_SHARE_KERNEL_CACHE");
        return options.get_share_kernel_cache();
    };
    EXPECT_FALSE(llrt::RunTimeOptions().get_share_kernel_cache());
    EXPECT_TRUE(read("1"));
    EXPECT_FALSE(read("0"));
}

TEST_F(SharedKernelCacheFixture, EqualCheckoutsShare) {
    const auto first = compile(a());
    EXPECT_EQ(compile(b()), first);
    EXPECT_EQ(compile(a()), first);
    // An absolute path is the same file
    EXPECT_EQ(compile(b(), {}, (b() / kernel).string()), first);
}

TEST_F(SharedKernelCacheFixture, SwitchedOffEachHasItsOwn) {
    rtoptions().set_share_kernel_cache(false);
    const auto first = compile(a());
    EXPECT_NE(compile(b()).name, first.name);
    EXPECT_EQ(compile(a()), first);
    // The key has only the path, as always
    write(a() / "op/kernels/part.hpp", "inline void part() { asm volatile(\"nop\"); }\n");
    const auto second = compile(a());
    EXPECT_EQ(second.name, first.name);
    EXPECT_NE(second.time, first.time);
}

TEST_F(SharedKernelCacheFixture, KeyHasAllThatDecides) {
    const auto name = compile(a()).name;
    EXPECT_NE(compile(b(), DataMovementConfig{.compile_args = {1}}).name, name);
    EXPECT_NE(compile(b(), DataMovementConfig{.defines = {{"SOME_DEFINE", "1"}}}).name, name);
    EXPECT_NE(compile(b(), DataMovementConfig{.noc = NOC::NOC_1}).name, name);
    // The same file in another place of the checkout
    fs::copy(b() / "op", b() / "op2", fs::copy_options::recursive);
    EXPECT_NE(compile(b(), {}, "op2/kernels/reader.cpp").name, name);
    write(b() / kernel, "void kernel_main() {}\n");
    EXPECT_NE(compile(b()).name, name);
}

TEST_F(SharedKernelCacheFixture, IncludeOrderIsInTheKey) {
    const auto hash = [&](const fs::path& root, const std::vector<fs::path>& dirs) {
        fs::current_path(root);
        Program program = CreateProgram(*devices_.at(0));
        const DataMovementConfig config{.compiler_include_paths = dirs};
        const KernelHandle handle = CreateKernel(program, kernel, CoreCoord{0, 0}, config);
        return program.impl().get_kernel(handle)->compute_hash();
    };
    const fs::path one = "op/kernels", two = "op/common";
    EXPECT_EQ(hash(a(), {one, two}), hash(b(), {one, two}));
    EXPECT_NE(hash(a(), {one, two}), hash(b(), {two, one}));
    EXPECT_NE(hash(a(), {one, two}), hash(b(), {one}));
}

TEST_F(SharedKernelCacheFixture, EditInOneLeavesTheOtherAlone) {
    const auto first = compile(a());
    write(b() / "op/kernels/part.hpp", "#pragma once\ninline void part() { asm volatile(\"nop; nop\"); }\n");
    const auto second = compile(b());
    EXPECT_NE(second.name, first.name);
    // Back and forth: each has its own, and nothing is compiled
    EXPECT_EQ(compile(a()), first);
    EXPECT_EQ(compile(b()), second);
    // The same edit in the first
    fs::copy_file(b() / "op/kernels/part.hpp", a() / "op/kernels/part.hpp", fs::copy_options::overwrite_existing);
    EXPECT_EQ(compile(a()), second);
}

TEST_F(SharedKernelCacheFixture, FilesOutsideTheCheckoutCountByTheirPath) {
    const auto outside = a().parent_path() / "outside/reader.cpp";
    write(outside, "void kernel_main() {}\n");
    const auto first = compile(a(), {}, outside.string());
    EXPECT_EQ(compile(b(), {}, outside.string()), first);
    write(a().parent_path() / "outside2/reader.cpp", "void kernel_main() {}\n");
    EXPECT_NE(compile(b(), {}, (a().parent_path() / "outside2/reader.cpp").string()).name, first.name);
}

TEST_F(SharedKernelCacheFixture, RunsFromHomeShareInBothDirections) {
    const std::string blank = "tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp";
    const fs::path home = fs::canonical(rtoptions().get_root_dir());
    fs::create_directories((b() / blank).parent_path());
    fs::copy_file(home / blank, b() / blank);

    const auto from_checkout = compile(b(), {}, blank);
    EXPECT_EQ(compile(home, {}, blank), from_checkout);

    fs::remove_all(from_checkout.elf.parent_path());
    const auto from_home = compile(home, {}, blank);
    EXPECT_EQ(from_home.name, from_checkout.name);
    // This checkout doesn't have the headers that the run from TT_METAL_HOME used: compiled once more, then for both
    const auto again = compile(b(), {}, blank);
    EXPECT_NE(again.time, from_home.time);
    EXPECT_EQ(compile(home, {}, blank), again);
    // With them it's shared at once
    fs::remove_all(from_checkout.elf.parent_path());
    const auto from_home_again = compile(home, {}, blank);
    fs::create_directory_symlink(home / "tt_metal", b() / "tt_metal");
    EXPECT_EQ(compile(b(), {}, blank), from_home_again);
}

}  // namespace tt::tt_metal
