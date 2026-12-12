{
  lib,
  stdenv,
  openvdb,
  boost,
  onetbb,
  python3,
}:
stdenv.mkDerivation {
  pname = "mi-vdb-density";
  version = "1";
  src = lib.cleanSource ./.;
  buildInputs = [
    openvdb
    boost
    onetbb
  ];
  nativeCheckInputs = [ python3 ];
  buildPhase = ''
    runHook preBuild
    $CXX -std=c++17 -O2 density.cpp -o mi-vdb-density -lopenvdb -ltbb
    runHook postBuild
  '';
  doCheck = true;
  checkPhase = ''
    runHook preCheck
    $CXX -std=c++17 -O1 fixture.cpp -o fixture -lopenvdb -ltbb
    python3 check.py
    runHook postCheck
  '';
  installPhase = ''
    install -Dm755 mi-vdb-density "$out/bin/mi-vdb-density"
  '';
  meta = {
    description = "Read a scalar OpenVDB density grid and preserve the affine index transform";
    mainProgram = "mi-vdb-density";
    platforms = lib.platforms.linux;
  };
}
