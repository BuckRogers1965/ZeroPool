gcc -std=c23 -O2 -march=armv8.7-a+i8mm+bf16+dotprod hello.c -lvulkan -lshaderc_shared -o hello && sudo ./hello
