{ pkgs ? import <nixpkgs> {} }:

pkgs.mkShell {
  packages = with pkgs; [
    python314Packages.ultralytics
    python314Packages.uvicorn
    python314Packages.websockets
    python314Packages.fastapi
    python314Packages.pillow
    #python314Packages.torchWithCuda #keeps recompiling from source, so unless you own a supercomputer, i recommend a venv and nix-ld
    python314
  ];
}