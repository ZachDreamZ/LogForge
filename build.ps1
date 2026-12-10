# build.ps1 — Universal Windows PowerShell build script for logjson-24m v6.1
$ErrorActionPreference = "Stop"

New-Item -ItemType Directory -Force -Path "bin" | Out-Null

if (Get-Command cl.exe -ErrorAction SilentlyContinue) {
    Write-Host "Building logjson-24m v6.1 Universal with MSVC cl.exe..."
    & cl.exe /nologo /O2 /EHsc /std:c++17 /MT train\cli.cpp /Fe:bin\logjson_cli.exe
    & cl.exe /nologo /O2 /EHsc /std:c++17 /MT train\infer.cpp /Fe:bin\infer.exe
    & cl.exe /nologo /O2 /EHsc /std:c++17 /MT train\train.cpp /Fe:bin\train.exe
    Remove-Item -ErrorAction SilentlyContinue cli.obj, infer.obj
} elseif (Get-Command g++ -ErrorAction SilentlyContinue) {
    Write-Host "Building logjson-24m v6.1 Universal with MinGW g++..."
    & g++ -O3 -march=x86-64 -static -static-libgcc -static-libstdc++ -pthread -std=c++17 train\cli.cpp -o bin\logjson_cli.exe
    & g++ -O3 -march=x86-64 -static -static-libgcc -static-libstdc++ -pthread -std=c++17 train\infer.cpp -o bin\infer.exe
    & g++ -O3 -march=x86-64 -static -static-libgcc -static-libstdc++ -pthread -std=c++17 train\train.cpp -o bin\train.exe
} elseif (Get-Command clang++ -ErrorAction SilentlyContinue) {
    Write-Host "Building logjson-24m v6.1 Universal with clang++..."
    & clang++ -O3 -march=x86-64 -std=c++17 train\cli.cpp -o bin\logjson_cli.exe
    & clang++ -O3 -march=x86-64 -std=c++17 train\infer.cpp -o bin\infer.exe
    & clang++ -O3 -march=x86-64 -std=c++17 train\train.cpp -o bin\train.exe
} else {
    Write-Error "No C++17 compiler found (cl.exe, g++, or clang++). Note: prebuilt bin\logjson_cli.exe is already included!"
}

Write-Host "Build complete: bin\logjson_cli.exe and bin\infer.exe"
& .\bin\logjson_cli.exe --help
