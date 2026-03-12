#!/usr/bin/env python3

from __future__ import annotations

import argparse
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx


EDGE_VALUE_KEYS = ("valuation", "value", "weight")


@dataclass
class RoundState:
    round_index: int
    preferred_graph: nx.Graph
    matching_edges: set[tuple[int, int]]
    constricted_buyers: set[int]
    overdemanded_sellers: set[int]
    prices_before: dict[int, float]
    prices_after: dict[int, float]
    price_increment: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute a market-clearing allocation from a bipartite market graph "
            "stored in GML format."
        )
    )
    parser.add_argument("graph_path", help="Path to the input .gml file.")
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Plot the preferred-seller graph. With --interactive, plot every round.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Print every algorithm round and, with --plot, display each round graph.",
    )
    return parser.parse_args()


def fail(message: str, exit_code: int = 1) -> None:
    print(f"Error: {message}", file=sys.stderr)
    raise SystemExit(exit_code)


def read_market_graph(graph_path: str) -> tuple[nx.Graph, list[int], list[int], dict[int, float]]:
    path = Path(graph_path)
    if not path.exists():
        fail(f"Input file does not exist: {path}")
    if not path.is_file():
        fail(f"Input path is not a file: {path}")
    if path.suffix.lower() != ".gml":
        fail("Input file must use the .gml extension.")

    try:
        graph = nx.read_gml(path, label="id")
    except FileNotFoundError:
        fail(f"Input file does not exist: {path}")
    except Exception as exc:
        fail(f"Unable to read GML file '{path}': {exc}")

    if graph.number_of_nodes() == 0:
        fail("The input graph is empty.")
    if graph.number_of_nodes() % 2 != 0:
        fail("The graph must contain 2n nodes so the market is balanced.")

    expected_nodes = list(range(graph.number_of_nodes()))
    actual_nodes = sorted(graph.nodes())
    if actual_nodes != expected_nodes:
        fail(
            "Node ids must be consecutive integers from 0 to 2n-1 so the bipartition can be inferred."
        )

    midpoint = graph.number_of_nodes() // 2
    sellers = list(range(midpoint))
    buyers = list(range(midpoint, graph.number_of_nodes()))

    if graph.number_of_edges() == 0:
        fail("The input graph has no edges.")

    prices: dict[int, float] = {}
    for seller in sellers:
        raw_price = graph.nodes[seller].get("price", 0)
        try:
            prices[seller] = float(raw_price)
        except (TypeError, ValueError) as exc:
            fail(f"Seller node {seller} has an invalid price value '{raw_price}': {exc}")

    for buyer in buyers:
        if "price" in graph.nodes[buyer]:
            graph.nodes[buyer].pop("price")

    for left, right, data in graph.edges(data=True):
        if (left in sellers and right in sellers) or (left in buyers and right in buyers):
            fail("All edges must connect a seller node in A to a buyer node in B.")
        valuation = extract_valuation(data)
        if math.isnan(valuation):
            fail(f"Edge ({left}, {right}) contains an invalid valuation.")

    return graph, sellers, buyers, prices


def extract_valuation(edge_data: dict) -> float:
    for key in EDGE_VALUE_KEYS:
        if key in edge_data:
            try:
                return float(edge_data[key])
            except (TypeError, ValueError) as exc:
                fail(f"Edge attribute '{key}' must be numeric: {exc}")
    numeric_values = [value for value in edge_data.values() if isinstance(value, (int, float))]
    if len(numeric_values) == 1:
        return float(numeric_values[0])
    fail(
        "Each edge must define a numeric valuation using one of the attributes: "
        f"{', '.join(EDGE_VALUE_KEYS)}."
    )


def valuation_for(graph: nx.Graph, seller: int, buyer: int) -> float:
    if graph.has_edge(seller, buyer):
        return extract_valuation(graph[seller][buyer])
    if graph.has_edge(buyer, seller):
        return extract_valuation(graph[buyer][seller])
    return float("-inf")


def build_preferred_seller_graph(
    graph: nx.Graph,
    sellers: list[int],
    buyers: list[int],
    prices: dict[int, float],
) -> nx.Graph:
    preferred_graph = nx.Graph()
    for seller in sellers:
        preferred_graph.add_node(
            seller,
            bipartite=0,
            kind="seller",
            price=prices[seller],
        )
    for buyer in buyers:
        preferred_graph.add_node(
            buyer,
            bipartite=1,
            kind="buyer",
        )

    for buyer in buyers:
        utilities: dict[int, float] = {}
        for seller in sellers:
            valuation = valuation_for(graph, seller, buyer)
            if valuation == float("-inf"):
                continue
            utilities[seller] = valuation - prices[seller]

        if not utilities:
            fail(f"Buyer node {buyer} has no incident seller edges.")

        best_utility = max(utilities.values())
        for seller, utility in utilities.items():
            if math.isclose(utility, best_utility, rel_tol=1e-9, abs_tol=1e-9):
                preferred_graph.add_edge(
                    seller,
                    buyer,
                    valuation=valuation_for(graph, seller, buyer),
                    utility=utility,
                )

    return preferred_graph


def maximum_matching_edges(preferred_graph: nx.Graph, sellers: list[int]) -> set[tuple[int, int]]:
    matching = nx.algorithms.bipartite.maximum_matching(preferred_graph, top_nodes=sellers)
    edges: set[tuple[int, int]] = set()
    for seller in sellers:
        buyer = matching.get(seller)
        if buyer is not None:
            edges.add((seller, buyer))
    return edges


def has_perfect_matching(matching_edges: set[tuple[int, int]], buyers: list[int]) -> bool:
    return len(matching_edges) == len(buyers)


def find_constricted_set(
    preferred_graph: nx.Graph,
    sellers: list[int],
    buyers: list[int],
    matching_edges: set[tuple[int, int]],
) -> tuple[set[int], set[int]]:
    matched_buyers = {buyer for _, buyer in matching_edges}
    unmatched_buyers = [buyer for buyer in buyers if buyer not in matched_buyers]
    if not unmatched_buyers:
        return set(), set()

    matched_by_seller = {seller: buyer for seller, buyer in matching_edges}
    reachable_buyers = set(unmatched_buyers)
    reachable_sellers: set[int] = set()
    queue = list(unmatched_buyers)

    while queue:
        buyer = queue.pop(0)
        for seller in preferred_graph.neighbors(buyer):
            if seller in reachable_sellers:
                continue
            reachable_sellers.add(seller)
            matched_buyer = matched_by_seller.get(seller)
            if matched_buyer is not None and matched_buyer not in reachable_buyers:
                reachable_buyers.add(matched_buyer)
                queue.append(matched_buyer)

    return reachable_buyers, reachable_sellers


def compute_price_increment(
    graph: nx.Graph,
    sellers: list[int],
    prices: dict[int, float],
    constricted_buyers: set[int],
    overdemanded_sellers: set[int],
) -> float:
    del sellers
    candidate_epsilons: list[float] = []

    for buyer in constricted_buyers:
        best_current = max(
            valuation_for(graph, seller, buyer) - prices[seller]
            for seller in overdemanded_sellers
        )
        for seller in graph.neighbors(buyer):
            if seller in overdemanded_sellers:
                continue
            alternative_utility = valuation_for(graph, seller, buyer) - prices[seller]
            epsilon = best_current - alternative_utility
            if epsilon > 1e-9:
                candidate_epsilons.append(epsilon)

    if candidate_epsilons:
        return min(candidate_epsilons)

    return 1.0


def run_market_clearing(
    graph: nx.Graph,
    sellers: list[int],
    buyers: list[int],
    prices: dict[int, float],
) -> tuple[list[RoundState], set[tuple[int, int]], dict[int, float], nx.Graph]:
    rounds: list[RoundState] = []

    while True:
        preferred_graph = build_preferred_seller_graph(graph, sellers, buyers, prices)
        matching_edges = maximum_matching_edges(preferred_graph, sellers)
        if has_perfect_matching(matching_edges, buyers):
            return rounds, matching_edges, prices, preferred_graph

        constricted_buyers, overdemanded_sellers = find_constricted_set(
            preferred_graph,
            sellers,
            buyers,
            matching_edges,
        )
        if not constricted_buyers or not overdemanded_sellers:
            fail("Unable to identify a constricted set from the preferred-seller graph.")

        increment = compute_price_increment(
            graph,
            sellers,
            prices,
            constricted_buyers,
            overdemanded_sellers,
        )
        prices_before = dict(prices)
        for seller in overdemanded_sellers:
            prices[seller] += increment
        prices_after = dict(prices)

        rounds.append(
            RoundState(
                round_index=len(rounds) + 1,
                preferred_graph=preferred_graph,
                matching_edges=matching_edges,
                constricted_buyers=constricted_buyers,
                overdemanded_sellers=overdemanded_sellers,
                prices_before=prices_before,
                prices_after=prices_after,
                price_increment=increment,
            )
        )


def format_prices(prices: dict[int, float]) -> str:
    parts = [f"{seller}:{price:.2f}" for seller, price in sorted(prices.items())]
    return "{" + ", ".join(parts) + "}"


def print_round_summary(round_state: RoundState) -> None:
    print(f"Round {round_state.round_index}")
    print(f"  Prices before: {format_prices(round_state.prices_before)}")
    print(f"  Matching: {sorted(round_state.matching_edges)}")
    print(f"  Constricted buyers: {sorted(round_state.constricted_buyers)}")
    print(f"  Overdemanded sellers: {sorted(round_state.overdemanded_sellers)}")
    print(f"  Price increment: {round_state.price_increment:.2f}")
    print(f"  Prices after: {format_prices(round_state.prices_after)}")


def print_final_summary(
    graph: nx.Graph,
    matching_edges: set[tuple[int, int]],
    prices: dict[int, float],
) -> None:
    print("Final market-clearing allocation")
    print(f"  Prices: {format_prices(prices)}")
    for seller, buyer in sorted(matching_edges):
        valuation = valuation_for(graph, seller, buyer)
        utility = valuation - prices[seller]
        print(
            f"  Seller {seller} matched with Buyer {buyer} "
            f"(valuation={valuation:.2f}, utility={utility:.2f})"
        )


def draw_preferred_graph(
    preferred_graph: nx.Graph,
    sellers: list[int],
    buyers: list[int],
    matching_edges: set[tuple[int, int]],
    title: str,
    constricted_buyers: set[int] | None = None,
    overdemanded_sellers: set[int] | None = None,
) -> None:
    constricted_buyers = constricted_buyers or set()
    overdemanded_sellers = overdemanded_sellers or set()

    positions: dict[int, tuple[float, float]] = {}
    seller_y = list(reversed(range(len(sellers))))
    buyer_y = list(reversed(range(len(buyers))))
    for index, seller in enumerate(sellers):
        positions[seller] = (0.0, seller_y[index])
    for index, buyer in enumerate(buyers):
        positions[buyer] = (2.0, buyer_y[index])

    seller_colors = ["#cc3311" if seller in overdemanded_sellers else "#4477aa" for seller in sellers]
    buyer_colors = ["#ee7733" if buyer in constricted_buyers else "#66ccee" for buyer in buyers]
    labels = {
        node: (
            f"S{node}\nprice={preferred_graph.nodes[node]['price']:.2f}"
            if node in sellers
            else f"B{node}"
        )
        for node in preferred_graph.nodes()
    }

    plt.figure(figsize=(10, 6))
    nx.draw_networkx_nodes(
        preferred_graph,
        positions,
        nodelist=sellers,
        node_shape="s",
        node_size=2200,
        node_color=seller_colors,
        edgecolors="#1f1f1f",
    )
    nx.draw_networkx_nodes(
        preferred_graph,
        positions,
        nodelist=buyers,
        node_shape="o",
        node_size=1800,
        node_color=buyer_colors,
        edgecolors="#1f1f1f",
    )

    matched = [edge for edge in preferred_graph.edges() if normalize_edge(edge) in matching_edges]
    unmatched = [edge for edge in preferred_graph.edges() if normalize_edge(edge) not in matching_edges]
    nx.draw_networkx_edges(preferred_graph, positions, edgelist=unmatched, width=1.5, edge_color="#999999")
    nx.draw_networkx_edges(preferred_graph, positions, edgelist=matched, width=3.0, edge_color="#117733")
    nx.draw_networkx_labels(preferred_graph, positions, labels=labels, font_size=10, font_weight="bold")

    edge_labels = {}
    for seller, buyer, data in preferred_graph.edges(data=True):
        edge_labels[(seller, buyer)] = f"v={data['valuation']:.2f}\nu={data['utility']:.2f}"
    nx.draw_networkx_edge_labels(preferred_graph, positions, edge_labels=edge_labels, font_size=8)

    plt.title(title)
    plt.axis("off")
    plt.tight_layout()


def normalize_edge(edge: tuple[int, int]) -> tuple[int, int]:
    left, right = edge
    return (left, right) if left < right else (right, left)


def maybe_plot(
    rounds: list[RoundState],
    final_graph: nx.Graph,
    sellers: list[int],
    buyers: list[int],
    final_matching: set[tuple[int, int]],
    interactive: bool,
) -> None:
    if interactive:
        for round_state in rounds:
            draw_preferred_graph(
                round_state.preferred_graph,
                sellers,
                buyers,
                round_state.matching_edges,
                title=(
                    f"Round {round_state.round_index}: preferred-seller graph "
                    f"(+{round_state.price_increment:.2f} on {sorted(round_state.overdemanded_sellers)})"
                ),
                constricted_buyers=round_state.constricted_buyers,
                overdemanded_sellers=round_state.overdemanded_sellers,
            )

    draw_preferred_graph(
        final_graph,
        sellers,
        buyers,
        final_matching,
        title="Final preferred-seller graph and market-clearing matching",
    )
    plt.show()


def main() -> None:
    args = parse_args()
    graph, sellers, buyers, prices = read_market_graph(args.graph_path)
    rounds, final_matching, final_prices, final_graph = run_market_clearing(
        graph,
        sellers,
        buyers,
        prices,
    )

    if args.interactive:
        for round_state in rounds:
            print_round_summary(round_state)

    print_final_summary(graph, final_matching, final_prices)

    if args.plot:
        maybe_plot(rounds, final_graph, sellers, buyers, final_matching, args.interactive)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        fail("Execution interrupted by user.", exit_code=130)