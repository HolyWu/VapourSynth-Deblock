project('Deblock', 'cpp',
    default_options: ['buildtype=release', 'b_lto=true', 'b_ndebug=if-release', 'cpp_std=c++20'],
    license: 'Apache-2.0 AND GPL-2.0-or-later',
    license_files: ['src/vectorclass/LICENSE', 'LICENSE'],
    meson_version: '>=1.6.0',
    version: '10.0',
)

libs = []

py = import('python').find_installation(pure: false)

sources = files('src/deblock.cpp', 'src/deblock_vulkan.cpp')

version = meson.project_version().split('.')

vulkan_dep = dependency('vulkan', required: false, version: '>=1.4.304')
if not (
    vulkan_dep.found() and
    meson.get_compiler('cpp').has_header_symbol('vulkan/vulkan_core.h', 'VK_API_VERSION_1_4', dependencies: vulkan_dep)
)
    vulkan_dep = subproject('vulkan-headers').get_variable('vulkan_headers_dep')
endif

add_project_arguments(
    '-DDEBLOCK_VERSION_MAJOR=@0@'.format(version[0].to_int()),
    '-DDEBLOCK_VERSION_MINOR=@0@'.format(version.get(1, '0').to_int()),
    '-DVS_USE_API_43',
    '-ffp-contract=fast',
    '-fno-math-errno',
    '-fno-trapping-math',
    '-I' + run_command(py, '-c', 'import vapoursynth as vs; print(vs.get_include())', check: true).stdout().strip(),
    language: 'cpp',
)

if host_machine.cpu_family() == 'x86_64'
    add_project_arguments('-DDEBLOCK_X86', language: 'cpp')

    sources += files('src/vectorclass/instrset_detect.cpp')

    foreach name, args : {
        'sse4': '-march=x86-64-v2',
        'avx2': '-march=x86-64-v3',
    }
        libs += static_library(name,
            files('src/deblock_' + name + '.cpp'),
            cpp_args: args,
            gnu_symbol_visibility: 'hidden',
        )
    endforeach
endif

shared_module('deblock',
    sources,
    dependencies: vulkan_dep.partial_dependency(compile_args: true, includes: true),
    gnu_symbol_visibility: 'hidden',
    install: true,
    install_dir: py.get_install_dir() / 'vapoursynth/plugins',
    link_with: libs,
    name_prefix: '',
)
