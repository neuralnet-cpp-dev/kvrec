#pragma once

// ══════════════════════════════════════════════════════════════════════════
//  mapped_file.hpp — 只读整文件内存映射（RAII）
//
//  用途：把"按绝对偏移随机访问一个大文件"的成本从"每次 seek+read"降到"页缓存命中"。
//  实测量级（Windows，2 KB 随机切片）：ifstream seek+read ≈ 97 µs/次，
//  映射直读 ≈ 0.84 µs/次（口径与复现见 neuralnet.cpp 仓
//  research/dataset_load/REPORT.md）。映射页由内核页缓存持有、可回收，
//  因此常驻内存不会变成"进程堆占用"。
//
//  ⚠ 契约：
//    · 只读；`bytes()` / `view_at()` 返回的视图**指向映射内部**，生命周期不超过本对象；
//    · 文件被其他进程截断/删除会影响映射视图的有效性 —— 调用方须保证被映射文件是
//      只读产物（本类不提供任何防护，也不持文件锁）；
//    · 空文件合法（size()==0，bytes() 为空视图，无映射）；
//    · 错误一律 `exstl::Result`（本库无异常）；平台调用失败带系统错误码与路径。
//
//  ⚠ 本头在 Windows 上会包含 <windows.h>（已前置 WIN32_LEAN_AND_MEAN / NOMINMAX）。
//    若调用方已在别处包含 <windows.h>，以调用方的宏设置为准。
// ══════════════════════════════════════════════════════════════════════════

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>

#include <exstl/errors.hpp>   // exSTL
#include <kvrec/kvrecord.hpp>  // KvReadAt（read_at() 的返回类型）

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace kvrec
{

class MappedFile
{
public:
    // 打开并映射整个文件（只读）。空文件合法；不存在/无权限/映射失败 → Result 错误。
    [[nodiscard]] static exstl::Result<MappedFile> open(const std::string& path)
    {
#if defined(_WIN32)
        std::wstring wpath;
        if (!utf8_to_wide_(path, wpath))
            EX_FAIL("MappedFile::open: 路径不是合法 UTF-8: " + path);
        HANDLE file = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                  OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file == INVALID_HANDLE_VALUE)
            EX_FAIL("MappedFile::open: 打开失败（Win32 " + std::to_string(GetLastError()) +
                    "）: " + path);
        LARGE_INTEGER size{};
        if (!GetFileSizeEx(file, &size))
        {
            const DWORD err = GetLastError();
            CloseHandle(file);
            EX_FAIL("MappedFile::open: 取文件大小失败（Win32 " + std::to_string(err) + "）: " + path);
        }
        MappedFile out;
        out.path_ = path;
        out.size_ = static_cast<std::uint64_t>(size.QuadPart);
        out.file_ = file;
        if (out.size_ == 0) return out;   // 空文件：不建映射，bytes() 为空视图

        HANDLE map = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (map == nullptr)
        {
            const DWORD err = GetLastError();
            CloseHandle(file);
            EX_FAIL("MappedFile::open: 建立映射失败（Win32 " + std::to_string(err) + "）: " + path);
        }
        void* base = MapViewOfFile(map, FILE_MAP_READ, 0, 0, 0);
        if (base == nullptr)
        {
            const DWORD err = GetLastError();
            CloseHandle(map);
            CloseHandle(file);
            EX_FAIL("MappedFile::open: 映射视图失败（Win32 " + std::to_string(err) + "）: " + path);
        }
        out.map_ = map;
        out.base_ = static_cast<const char*>(base);
        return out;
#else
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) EX_FAIL("MappedFile::open: 打开失败（errno " + std::to_string(errno) + "）: " + path);
        struct stat st{};
        if (::fstat(fd, &st) != 0)
        {
            const int err = errno;
            ::close(fd);
            EX_FAIL("MappedFile::open: fstat 失败（errno " + std::to_string(err) + "）: " + path);
        }
        MappedFile out;
        out.path_ = path;
        out.size_ = static_cast<std::uint64_t>(st.st_size);
        out.fd_ = fd;
        if (out.size_ == 0) return out;

        void* base = ::mmap(nullptr, static_cast<std::size_t>(out.size_), PROT_READ, MAP_PRIVATE, fd, 0);
        if (base == MAP_FAILED)
        {
            const int err = errno;
            ::close(fd);
            EX_FAIL("MappedFile::open: mmap 失败（errno " + std::to_string(err) + "）: " + path);
        }
        out.base_ = static_cast<const char*>(base);
        return out;
#endif
    }

    MappedFile() = default;
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    MappedFile(MappedFile&& other) noexcept { take_(other); }
    MappedFile& operator=(MappedFile&& other) noexcept
    {
        if (this != &other)
        {
            release_();
            take_(other);
        }
        return *this;
    }

    ~MappedFile() { release_(); }

    // 整文件视图（零拷贝；空文件 = 空视图）
    [[nodiscard]] std::string_view bytes() const noexcept
    {
        return (base_ == nullptr) ? std::string_view{}
                                  : std::string_view(base_, static_cast<std::size_t>(size_));
    }

    [[nodiscard]] std::uint64_t size() const noexcept { return size_; }
    [[nodiscard]] const std::string& path() const noexcept { return path_; }
    [[nodiscard]] bool empty() const noexcept { return size_ == 0; }

    // 零拷贝切片 [addr, addr+len)；越界 → Result 错误（不做钳制）。
    [[nodiscard]] exstl::Result<std::string_view> view_at(std::uint64_t addr,
                                                          std::uint64_t len) const
    {
        if (addr > size_ || len > size_ - addr)
            EX_FAIL("MappedFile::view_at: 越界读取（addr=" + std::to_string(addr) + ", len=" +
                    std::to_string(len) + ", size=" + std::to_string(size_) + "）: " + path_);
        if (len == 0) return std::string_view{};
        return std::string_view(base_ + addr, static_cast<std::size_t>(len));
    }

    // 供 KeyValueRecord::parse_at 使用的字节源（语义同 kvrec_memory_source，带越界检查）。
    // 返回拷贝（每次取一个值块；记录解析只取小段），大块数据请直接用 view_at。
    [[nodiscard]] KvReadAt read_at() const
    {
        return [this](std::uint64_t addr, std::uint64_t len) -> exstl::Result<std::string>
        {
            EX_TRY(v, view_at(addr, len));
            return std::string(*v);
        };
    }

    // 页级预取提示（把区间前调进页缓存；纯性能提示，失败静默）。
    void prefetch(std::uint64_t addr, std::uint64_t len) const noexcept
    {
        if (base_ == nullptr || len == 0 || addr >= size_) return;
        if (len > size_ - addr) len = size_ - addr;
#if defined(_WIN32)
        // 逐页读一次，令内核把缺页提前（无 madvise 的等价物；页已驻留时为纯读，代价可忽略）
        volatile char sink = 0;
        constexpr std::uint64_t kPage = 4096;
        for (std::uint64_t off = addr; off < addr + len; off += kPage) sink = base_[off];
        (void)sink;
#elif defined(MADV_WILLNEED)
        // 映射基址不一定页对齐到 addr —— 对齐到页边界再提示
        const long page = ::sysconf(_SC_PAGESIZE);
        const std::uint64_t aligned = addr - (addr % static_cast<std::uint64_t>(page));
        (void)::madvise(const_cast<char*>(base_ + aligned),
                        static_cast<std::size_t>(len + (addr - aligned)), MADV_WILLNEED);
#else
        (void)addr;
        (void)len;
#endif
    }

private:
#if defined(_WIN32)
    static bool utf8_to_wide_(const std::string& in, std::wstring& out)
    {
        if (in.empty())
        {
            out.clear();
            return true;
        }
        const int need = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, in.c_str(),
                                             static_cast<int>(in.size()), nullptr, 0);
        if (need <= 0) return false;
        out.resize(static_cast<std::size_t>(need));
        return MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, in.c_str(),
                                   static_cast<int>(in.size()), out.data(), need) == need;
    }
#endif

    void take_(MappedFile& other) noexcept
    {
        path_ = std::move(other.path_);
        base_ = other.base_;
        size_ = other.size_;
        other.base_ = nullptr;
        other.size_ = 0;
        other.path_.clear();
#if defined(_WIN32)
        map_ = other.map_;
        file_ = other.file_;
        other.map_ = nullptr;
        other.file_ = nullptr;
#else
        fd_ = other.fd_;
        other.fd_ = -1;
#endif
    }

    void release_() noexcept
    {
        if (base_ != nullptr)
        {
#if defined(_WIN32)
            UnmapViewOfFile(base_);
#else
            ::munmap(const_cast<char*>(base_), static_cast<std::size_t>(size_));
#endif
            base_ = nullptr;
        }
#if defined(_WIN32)
        if (map_ != nullptr)
        {
            CloseHandle(static_cast<HANDLE>(map_));
            map_ = nullptr;
        }
        if (file_ != nullptr)
        {
            CloseHandle(static_cast<HANDLE>(file_));
            file_ = nullptr;
        }
#else
        if (fd_ >= 0)
        {
            ::close(fd_);
            fd_ = -1;
        }
#endif
        size_ = 0;
    }

    std::string path_;
    const char* base_ = nullptr;
    std::uint64_t size_ = 0;
#if defined(_WIN32)
    void* map_ = nullptr;
    void* file_ = nullptr;
#else
    int fd_ = -1;
#endif
};

}  // namespace kvrec
