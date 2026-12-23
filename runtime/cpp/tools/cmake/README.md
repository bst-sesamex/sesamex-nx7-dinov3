# CMake helpers

The reference template describes a shared `common_setup.cmake`. The DINOv3 project uses `app/c/build.sh` and does not provide a verifiable CMake helper at the mapped runtime path.

- C++ standard and Release defaults: 项目材料中未找到可验证的 `common_setup.cmake` 配置。
- OpenCV discovery: C++ App uses the build script; exact `find_package` configuration is not verifiable from the materials.
- Runtime libraries: `libbsnnrt.so` is required; `libbsrpc` and `/usr/lib` placement are not verifiable for this project.
- Include paths: project-specific board include path is not verifiable in the GitLab documentation view.
- Source collection: the actual C++ build behavior is defined by `app/c/build.sh`, `engine.c`, `engine.h` and `main.cpp`, not by a documented CMake helper.

The output keeps this short nested README because it is part of the reference document set; no unsupported CMake command or dependency has been invented.
