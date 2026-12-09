@echo off
rem 프로젝트 안의 .NET SDK(tools\dotnet)를 쓰고, 빌드 캐시·설정도 프로젝트 안(.cache)에 둔다.
rem 기본값이면 %%USERPROFILE%%\.nuget, %%USERPROFILE%%\.dotnet, %%LOCALAPPDATA%%\NuGet, %%TEMP%% 에 쓰인다.
rem   csharp\dotnet.cmd build csharp\ExaChat -c Release
rem 이 파일은 CRLF 줄바꿈으로 둘 것. LF 면 cmd 가 한글 주석에서 줄을 잘못 끊어 set 줄이 무시됨
setlocal
set "C=%~dp0..\.cache"
set "DOTNET_CLI_HOME=%C%\dotnet"
set "NUGET_PACKAGES=%C%\nuget\packages"
set "NUGET_HTTP_CACHE_PATH=%C%\nuget\http-cache"
set "NUGET_PLUGINS_CACHE_PATH=%C%\nuget\plugins-cache"
set "TEMP=%C%\tmp"
set "TMP=%C%\tmp"
rem NuGet 사용자 설정(NuGet.Config)도 %%APPDATA%% 대신 프로젝트 안 (깨끗한 PC 에서 첫 restore 가 만드는 파일)
set "APPDATA=%C%\appdata"
set "DOTNET_CLI_TELEMETRY_OPTOUT=1"
set "DOTNET_NOLOGO=1"
rem 첫 실행 때 사용자 PATH 에 .dotnet\tools 를 넣거나 개발 인증서를 만들지 않게
set "DOTNET_ADD_GLOBAL_TOOLS_TO_PATH=false"
set "DOTNET_GENERATE_ASPNET_CERTIFICATE=false"
if not exist "%C%\tmp" mkdir "%C%\tmp"
"%~dp0..\tools\dotnet\dotnet.exe" %*
