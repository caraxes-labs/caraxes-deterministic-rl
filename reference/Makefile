NVCC ?= nvcc
ARCH ?= sm_80

libcaraxes_ref_rmsnorm.so: batch_invariant_rmsnorm.cu
	$(NVCC) -O3 -std=c++17 -arch=$(ARCH) -Xptxas=-v -shared -Xcompiler -fPIC $< -o $@

clean:
	rm -f libcaraxes_ref_rmsnorm.so
