cmake_minimum_required(VERSION 3.8)
project(fast_lio)
# 챔버(Pod) 스텁 — package.xml 참조. launch/ 와 config/ 디렉터리만 설치한다.
find_package(ament_cmake REQUIRED)
install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME})
ament_package()
