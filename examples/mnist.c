#include "lib.h"
#include <stdlib.h>

struct linear {
	struct node *weights;
	struct node *bias;
};

int main(void) {
	struct tape *t = tape_init(10);
	tape_free(t);
	return EXIT_SUCCESS;
}
