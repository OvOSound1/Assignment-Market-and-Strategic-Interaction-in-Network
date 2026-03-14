# CECS 427 - Graph Algorithms Assignment

**Team Members:**
- Francisco Fausto - 032313032 
- Tiffany Lin - 030451783

## Project Description

This Python application advances the concepts of Market and Strategic Interaction in Network by implementing a market-clearing algorithm for a balanced bipartite market stored in GML format.

### DISCLAIMER

Using Python 3.12.10 64 Bit from Microsoft Store for Windows. Code may not work on other Python versions or operating systems.


## Files

- `market_strategy.py`: reads a market graph, computes the preferred-seller graph round by round, finds constricted sets, updates seller prices, and prints the final market-clearing matching.
- `market.gml`: sample input graph you can use to test the program.

## Required Libraries
- Python 3.10+
- `networkx`
- `matplotlib`

Install dependencies with:

```bash
python -m pip install networkx matplotlib
```

## Input Format (from assignment)

The program expects a `.gml` file describing a balanced bipartite graph with `2n` nodes:

- seller nodes are `0` through `n-1`
- buyer nodes are `n` through `2n-1`
- each seller node may define a `price` attribute
- each edge between a seller and buyer must define a valuation attribute named `valuation`, `value`, or `weight`

Example edge:

```gml
edge [
  source 0
  target 2
  valuation 9
]
```

## Usage

Run the script exactly as required by the assignment:

```bash
python ./market_strategy.py market.gml --plot --interactive
```

You can also run without plotting:

```bash
python ./market_strategy.py market.gml --interactive
```

## What the Program Does

1. Loads the GML market graph.
2. Builds the preferred-seller graph from buyer valuations minus seller prices.
3. Computes a maximum matching.
4. If the matching is not perfect, finds a constricted buyer set and the overdemanded sellers.
5. Raises the prices of the overdemanded sellers by the smallest amount that can change buyer preferences.
6. Repeats until a market-clearing matching exists.

## Error Handling

The script checks for:

- missing files
- invalid file extensions
- unreadable or malformed GML
- empty graphs
- odd numbers of nodes
- non-consecutive node ids
- invalid seller prices
- missing or invalid edge valuations
- edges that do not cross the bipartition

## Sample Output

For the included `market.gml`, the algorithm increases the price of seller `0` by `1.0` and then finds a perfect matching.