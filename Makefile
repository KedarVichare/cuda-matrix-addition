NVCC = nvcc
ARCH = -arch=sm_75
OPTIM = -O2

all: matrix_add

matrix_add: matrix_add.cu
	$(NVCC) $(ARCH) $(OPTIM) -o matrix_add matrix_add.cu

run: matrix_add
	./matrix_add

profile: matrix_add
	nvprof ./matrix_add

clean:
	rm -f matrix_add *.o

.PHONY: all run profile clean
