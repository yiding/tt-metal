// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Device-free (mock Blackhole) coverage for kernels in Rust: a source file .rs is compiled and linked by the toolchain
// of TT_METAL_RUST_TOOLCHAIN and not by GCC. The toolchain here is a script that logs its calls and gives them to GCC,
// which is possible because the generated file includes the kernel's file: so the "Rust" of these tests is C++.

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <unistd.h>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

#include <tt-metalium/experimental/offline_kernel_compile.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/kernel_types.hpp>
#include <tt-metalium/tt_metal.hpp>

#include "impl/context/metal_context.hpp"
#include "impl/kernels/kernel.hpp"
#include "impl/program/program_impl.hpp"
#include "jit_build/build.hpp"
#include "jit_build/build_env_manager.hpp"
#include "llrt/rtoptions.hpp"
#include "mock_blackhole_fixture.hpp"

namespace tt::tt_metal {

namespace fs = std::filesystem;
using ::testing::AllOf;
using ::testing::HasSubstr;
using ::testing::Not;
using ::testing::ThrowsMessage;

class RustKernelMockBlackholeFixture : public MockBlackholeMeshDispatchFixture {
protected:
    void SetUp() override {
        MockBlackholeMeshDispatchFixture::SetUp();
        auto pattern = (fs::temp_directory_path() / "rust_kernel_XXXXXX").string();
        ASSERT_NE(mkdtemp(pattern.data()), nullptr);
        root_ = pattern;
        toolchain_before_ = rtoptions().get_rust_toolchain_dir();
        flags_before_ = rtoptions().get_rust_flags();
        rtoptions().set_rust_flags("");
        write(root_ / "kernel.rs", "#include \"part.rs\"\nvoid kernel_main() { part(); }\n");
        write(root_ / "part.rs", "inline void part() {}\n");
    }
    void TearDown() override {
        rtoptions().set_rust_toolchain_dir(toolchain_before_);
        rtoptions().set_rust_flags(flags_before_);
        jit_build_cache_clear();
        fs::remove_all(root_);
        MockBlackholeMeshDispatchFixture::TearDown();
    }

    static llrt::RunTimeOptions& rtoptions() { return MetalContext::instance().rtoptions(); }

    static void write(const fs::path& path, const std::string& text) {
        fs::create_directories(path.parent_path());
        std::ofstream file(path);
        file << text;
        file.close();
        ASSERT_FALSE(file.fail());
    }

    fs::path make_toolchain(const std::string& name, const std::string& version) {
        const fs::path dir = root_ / name;
        const fs::path script = dir / "bin/tt-rust-kernel";
        write(dir / "version", version + "\n");
        write(script, R"(#!/bin/sh
dir=$(dirname "$0")/..
case " $* " in *" --version "*) cat "$dir/version"; exit;; esac
echo "$*" >> "$dir/calls"
for x; do
    shift
    case $x in
        --sfpi=*) sfpi=${x#--sfpi=};;
        --kernel=*|--simulator|--unchecked) ;;
        *) set -- "$@" "$x";;
    esac
done
exec "$sfpi/compiler/bin/riscv-tt-elf-g++" "$@"
)");
        fs::permissions(script, fs::perms::owner_all);
        return dir;
    }

    static std::vector<std::string> calls(const fs::path& toolchain) {
        std::ifstream file(toolchain / "calls");
        std::vector<std::string> lines;
        for (std::string line; std::getline(file, line);) {
            lines.push_back(line);
        }
        return lines;
    }

    // Compiles the kernel as a new process would: only what is on disk counts. Returns its name, with the hash.
    std::string compile(const fs::path& source, bool compute = false) {
        jit_build_cache_clear();
        distributed::MeshDevice* device = devices_.at(0).get();
        Program program = CreateProgram(*device);
        const KernelHandle handle =
            compute ? CreateKernel(program, source.string(), CoreCoord{0, 0}, ComputeConfig{})
                    : CreateKernel(program, source.string(), CoreCoord{0, 0}, DataMovementConfig{});
        program.impl().compile(device);
        return program.impl().get_kernel(handle)->get_full_kernel_name();
    }

    fs::path root_;

private:
    std::string toolchain_before_;
    std::string flags_before_;
};

TEST_F(RustKernelMockBlackholeFixture, RustIsAFileWithTheExtensionRs) {
    const auto is_rust = [&](const std::string& name) {
        write(root_ / name, "");
        return KernelSource::from_path(DEFAULT_CONTEXT_ID, root_ / name).is_rust();
    };
    EXPECT_TRUE(is_rust("reader.rs"));
    EXPECT_FALSE(is_rust("reader.cpp"));
    EXPECT_FALSE(is_rust("kernels.rs/reader.cpp"));
    EXPECT_FALSE(is_rust("rs"));
    EXPECT_FALSE(KernelSource::from_source("#include \"x.rs\"").is_rust());
}

TEST(KernelSourceLanguage, RustTextIsRecognised) {
    EXPECT_TRUE(KernelSource::from_source("#![allow(unsafe_code)]\nfn f() {}").is_rust_text());
    EXPECT_TRUE(KernelSource::from_source("// A kernel\nuse crate::safe::*;\n").is_rust_text());
    EXPECT_FALSE(KernelSource::from_source("#include <x>\nvoid kernel_main() {}  // not use crate::\n").is_rust_text());
}

TEST_F(RustKernelMockBlackholeFixture, SettingsAreReadFromTheEnvironment) {
    ASSERT_EQ(setenv("TT_METAL_RUST_TOOLCHAIN", "/some/./toolchain", 1), 0);
    ASSERT_EQ(setenv("TT_METAL_RUST_FLAGS", "--unchecked", 1), 0);
    const llrt::RunTimeOptions options;
    unsetenv("TT_METAL_RUST_TOOLCHAIN");
    unsetenv("TT_METAL_RUST_FLAGS");
    EXPECT_EQ(options.get_rust_toolchain_dir(), "/some/toolchain");
    EXPECT_EQ(options.get_rust_flags(), "--unchecked");
}

TEST_F(RustKernelMockBlackholeFixture, OnlyRustGoesToTheRustToolchain) {
    const auto toolchain = make_toolchain("toolchain", "one");
    rtoptions().set_rust_toolchain_dir(toolchain.string());

    compile("tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp");
    EXPECT_TRUE(calls(toolchain).empty());

    compile(root_ / "kernel.rs");
    const auto commands = calls(toolchain);
    ASSERT_EQ(commands.size(), 2);  // compile, link
    EXPECT_THAT(
        commands[0],
        AllOf(
            HasSubstr(" --kernel=" + (root_ / "kernel.rs").string() + " "),
            HasSubstr(" -c "),
            Not(HasSubstr("pch"))));
    EXPECT_THAT(commands[1], AllOf(HasSubstr("--just-symbols="), HasSubstr("noc.o"), Not(HasSubstr("--kernel="))));
    for (const auto& command : commands) {
        EXPECT_THAT(command, HasSubstr("--sfpi=/"));
    }
}

TEST_F(RustKernelMockBlackholeFixture, ComputeKernelIsCompiledForEachProcessor) {
    const auto toolchain = make_toolchain("toolchain", "one");
    rtoptions().set_rust_toolchain_dir(toolchain.string());
    compile(root_ / "kernel.rs", /*compute=*/true);
    const auto commands = calls(toolchain);
    EXPECT_EQ(commands.size(), 6);
    for (const char* define : {"-DUCK_CHLKC_UNPACK", "-DUCK_CHLKC_MATH", "-DUCK_CHLKC_PACK"}) {
        const auto has_define = [&](const std::string& command) { return command.find(define) != std::string::npos; };
        EXPECT_EQ(std::ranges::count_if(commands, has_define), 1) << define;
    }
}

TEST_F(RustKernelMockBlackholeFixture, ChangedFilesAreCompiledAgain) {
    const auto toolchain = make_toolchain("toolchain", "one");
    rtoptions().set_rust_toolchain_dir(toolchain.string());
    const auto name = compile(root_ / "kernel.rs");
    ASSERT_EQ(calls(toolchain).size(), 2);

    EXPECT_EQ(compile(root_ / "kernel.rs"), name);
    EXPECT_EQ(calls(toolchain).size(), 2);

    write(root_ / "part.rs", "inline void part() { asm volatile(\"nop\"); }\n");
    EXPECT_EQ(compile(root_ / "kernel.rs"), name);
    EXPECT_EQ(calls(toolchain).size(), 4);
}

TEST_F(RustKernelMockBlackholeFixture, ToolchainVersionIsInTheCacheKeyOfRustKernelsOnly) {
    const std::string cpp = "tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp";
    const auto one = make_toolchain("one", "version one");
    const auto moved = make_toolchain("moved", "version one");
    const auto two = make_toolchain("two", "version two");

    rtoptions().set_rust_toolchain_dir(one.string());
    const auto rust_name = compile(root_ / "kernel.rs");
    const auto cpp_name = compile(cpp);

    // The same version in another place: the kernel is there already.
    rtoptions().set_rust_toolchain_dir(moved.string());
    EXPECT_EQ(compile(root_ / "kernel.rs"), rust_name);
    EXPECT_TRUE(calls(moved).empty());

    rtoptions().set_rust_toolchain_dir(two.string());
    EXPECT_NE(compile(root_ / "kernel.rs"), rust_name);
    EXPECT_EQ(calls(two).size(), 2);
    EXPECT_EQ(compile(cpp), cpp_name);
}

TEST_F(RustKernelMockBlackholeFixture, PrecompiledBinariesAreFoundByTheToolchainVersion) {
    distributed::MeshDevice* device = devices_.at(0).get();
    const auto one = make_toolchain("one", "version one");
    const auto same = make_toolchain("same", "version one");
    const auto two = make_toolchain("two", "version two");
    rtoptions().set_rust_toolchain_dir(one.string());
    compile(root_ / "kernel.rs");
    // The cache has the layout of a directory with precompiled kernels.
    const fs::path precompiled = root_ / "precompiled";
    fs::create_directories(precompiled);
    fs::copy(
        MetalContext::instance()
            .build_env_manager()
            .get_device_build_env(device->build_id())
            .build_env.get_out_kernel_root_path() +
            "kernel",
        precompiled / "kernel",
        fs::copy_options::recursive);

    using Config = experimental::PrecompiledKernelConfig;
    const auto load = [&](const fs::path& toolchain) {
        rtoptions().set_rust_toolchain_dir(toolchain.string());
        jit_build_cache_clear();
        Program program = CreateProgram(*device);
        experimental::CreateKernelFromPrecompiled(
            program,
            (root_ / "kernel.rs").string(),
            CoreCoord{0, 0},
            DataMovementConfig{},
            Config{.precompiled_dir = precompiled.string(), .fallback_policy = Config::FallbackPolicy::Error});
        program.impl().compile(device);
    };
    EXPECT_NO_THROW(load(same));
    EXPECT_TRUE(calls(same).empty());
    EXPECT_THROW(load(two), experimental::PrecompiledKernelNotFoundError);
}

TEST_F(RustKernelMockBlackholeFixture, MissingToolchainSaysWhereItWasLookedFor) {
    const auto missing = root_ / "missing";
    rtoptions().set_rust_toolchain_dir(missing.string());
    EXPECT_THAT(
        [&] { compile(root_ / "kernel.rs"); },
        ThrowsMessage<std::exception>(
            AllOf(HasSubstr("TT_METAL_RUST_TOOLCHAIN"), HasSubstr((missing / "bin/tt-rust-kernel").string()))));
    // Nothing else needs it.
    EXPECT_NO_THROW(compile("tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp"));

    rtoptions().set_rust_toolchain_dir("");
    const std::string default_dir = rtoptions().get_root_dir() + "runtime/rust-toolchain";
    if (!fs::exists(default_dir)) {
        EXPECT_THAT(
            [&] { compile(root_ / "kernel.rs"); },
            ThrowsMessage<std::exception>(AllOf(HasSubstr("TT_METAL_RUST_TOOLCHAIN"), HasSubstr(default_dir))));
    }
}

TEST_F(RustKernelMockBlackholeFixture, RustAsTextIsRefused) {
    distributed::MeshDevice* device = devices_.at(0).get();
    Program program = CreateProgram(*device);
    CreateKernelFromString(program, "use crate::safe::*;\n", CoreCoord{0, 0}, DataMovementConfig{});
    EXPECT_THAT(
        [&] { program.impl().compile(device); },
        ThrowsMessage<std::exception>(HasSubstr("has to be a file with the extension .rs")));
}

}  // namespace tt::tt_metal
