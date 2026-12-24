- A grid of simple multiply-add units where numbers flow from neighbour to neighbour, so each value is fetched from memory once and then reused many times along the way.

 
 e.g. Computing $y=xW$:

![Understanding Matrix Multiplication on a Weight-Stationary Systolic Architecture | Telesens](https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcSngn2hRX-aMzWviuQXFjwwWhnRzFP5I5zsoFkO9GvqJQ&s=10)

1. **Weights stay still.** Each cell of the grid holds one weight $W_{kj}$.
2. **Inputs move right.** $x_k$ enters row $k$ from the left and passes through every cell in that row.
3. **Partial sums move down.** Each cell computes

$$\text{sum}_{\text{out}} = \text{sum}_{\text{in}} + x_k \cdot W_{kj}$$

By the bottom of column $j$, the sum has collected every term, so out comes $y_j = \sum_k x_k W_{kj}$.