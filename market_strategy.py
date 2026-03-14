#!/usr/bin/env python3

"""
CECS 427 - Market and Strategic Interaction in Network

Group 24: Tiffany Lin & Francisco Fausto

"""

#DISCLAIMER: Using Python 3.12.10 64 Bit from Microsoft Store for Windows

#Necessary Imported Libraries

from __future__ import annotations

import argparse
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot 
import networkx


EDGE_VALUE_KEYS = ("valuation", "value", "weight")

#dataclass to store the state of the market at each round
@dataclass
class RoundState:
    round_index: int
    preferred_graph: networkx.Graph
    matching_edges: set[tuple[int, int]]
    constricted_buyers: set[int]
    overdemanded_sellers: set[int]
    prices_before: dict[int, float]
    prices_after: dict[int, float]
    price_increment: float


#parsing arguments from input cmdl
def parse_args() -> argparse.Namespace:
    #Set up argument parser
    parser = argparse.ArgumentParser(description = "Compute a market-clearing allocation from a bipartite market graph stored in GML format.")
    
    #add graph path argument
    parser.add_argument("graph_path", help = "path to the input .gml file.")
    
    #add plot argument
    parser.add_argument("--plot", action = "store_true", help = "Requests that the graph be plotted. This parameter triggers the visualization of the graph, which can include plotting nodes, edges, and possibly additional metrics or shortest path highlights.",)
    
    #add interactive argument
    parser.add_argument("--interactive", action = "store_true", help = "Requests that the program show the output of every round graph. A round is defined as obtaining the preference seller graph, compute the constricted sets via matching, and update the valuation.")
    
    return parser.parse_args()


#ERROR HANDLING
def fail(message: str, exit_code: int = 1) -> None:
    #Print error message and exit
    print(f"Error: {message}", file = sys.stderr)
    raise SystemExit(exit_code)

#function to read the market graph from gml file; error handling included
def read_market_graph(graph_path: str) -> tuple[networkx.Graph, list[int], list[int], dict[int, float]]:
    path = Path(graph_path)
    if not path.exists():
        fail(f"Input file does not exist: {path}")
    if not path.is_file():
        fail(f"Input path is not a file: {path}")
    if path.suffix.lower() != ".gml":
        fail("Input file must use the .gml extension.")

    try:
        #reading the GML file; making sure evrything exists and is correct
        graph = networkx.read_gml(path, label = "id")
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
        fail("Node ids must be consecutive integers from 0 to 2n-1 so the bipartition can be inferred.")

    midpoint = graph.number_of_nodes() // 2
    sellers = list(range(midpoint))
    buyers = list(range(midpoint, graph.number_of_nodes()))

    if graph.number_of_edges() == 0:
        fail("The input graph has no edges.")


    #extracting prices from seller nodes
    prices: dict[int, float] = {}
    for s in sellers:
        raw_price = graph.nodes[s].get("price", 0)
        try:
            prices[s] = float(raw_price)
        except (TypeError, ValueError) as exc:
            fail(f"Seller node {s} has an invalid price value '{raw_price}': {exc}")

    for b in buyers:
        if "price" in graph.nodes[b]:
            graph.nodes[b].pop("price")

    #verify edges are bipartite and contain valid valuations
    #checking if edges are bipartite and contain valid valuations
    for left, right, data in graph.edges(data = True):
        if (left in sellers and right in sellers) or (left in buyers and right in buyers):
            fail("All edges must connect a seller node in A to a buyer node in B.")
        v = extract_valuation(data)

        #checking if the valuation is valid
        if math.isnan(v):
            fail(f"Edge ({left}, {right}) contains an invalid valuation.")

    return graph, sellers, buyers, prices


def extract_valuation(edge_data: dict) -> float:
    #finding a valuation from the predefined keys
    for key in EDGE_VALUE_KEYS:
        if key in edge_data:
            try:
                return float(edge_data[key])
            except (TypeError, ValueError) as exc:
                fail(f"Edge attribute '{key}' must be numeric: {exc}")
                
    #collecting all numeric values if keys do not match
    nums = []
    for value in edge_data.values():
        if isinstance(value, (int, float)):
            try:
                nums.append(float(value))
            except (TypeError, ValueError) as exc:
                fail(f"Edge attribute '{value}' must be numeric: {exc}")
            
    #if there is only one numeric value, return it
    if len(nums) == 1:
        return nums[0]
        
    fail("Each edge must define a numeric valuation using one of the attributes: 1. valuation 2. value 3. weight")


#helper function to get the valuation for an edge
def get_valuation(graph: networkx.Graph, seller: int, buyer: int) -> float:
    if graph.has_edge(seller, buyer):
        return extract_valuation(graph[seller][buyer])

    if graph.has_edge(buyer, seller):
        return extract_valuation(graph[buyer][seller])

    return float("-inf")


def build_preferred_seller_graph(
    graph: networkx.Graph,
    sellers: list[int],
    buyers: list[int],
    prices: dict[int, float],) -> networkx.Graph:
    #Initialize the preferred seller graph


    """
    This function builds the preferred-seller graph from the market graph.
        graph: The market graph.
        sellers: The list of seller nodes.
        buyers: The list of buyer nodes.
        prices: The dictionary of seller prices.

    """

    #pref_graph is the preferred seller graph
    pref_graph = networkx.Graph()
    
    #add seller nodes with attributes
    for s in sellers:
        pref_graph.add_node(s, bipartite = 0, kind = "seller", price = prices[s])
        
    #add buyer nodes with attributes
    for b in buyers:
        pref_graph.add_node(b, bipartite = 1, kind = "buyer")

    #determine preferred edges based on utility
    #best_u is the maximum utility for the buyer
    for b in buyers:
        u: dict[int, float] = {}
        for s in sellers:
            v = get_valuation(graph, s, b)
            #if the valuation is negative, skip it
            if v < 0:
                continue
            u[s] = v - prices[s]

        if not u:
            fail(f"Buyer node {b} has no incident seller edges.")

		#find the maximum utility for the buyer
        best_u = max(u.values())
        
        #add edges for sellers that provide the maximum utility
        for s, u_val in u.items():
            if math.isclose(u_val, best_u, rel_tol = 1e-9, abs_tol = 1e-9):
                pref_graph.add_edge(s, b, valuation = get_valuation(graph, s, b), utility = u_val)

    return pref_graph


def maximum_matching_edges(pref_graph: networkx.Graph, sellers: list[int]) -> set[tuple[int, int]]:
    #computing the maximum bipartite matching

    """
    This function computes the maximum bipartite matching from the preferred seller graph.
        preferred_graph: The preferred seller graph.
        sellers: The list of seller nodes.

    """
    m = networkx.algorithms.bipartite.maximum_matching(pref_graph, top_nodes = sellers)
    
    #res is the set of matching edges
    res = set()
    for s in sellers:
        b = m.get(s)
        if b is not None:
            res.add((s, b))
            
    return res


def has_perfect_matching(matching_edges: set[tuple[int, int]], buyers: list[int]) -> bool:
    """
    This function checks if the matching is perfect.
        matching_edges: The set of matching edges.
        buyers: The list of buyer nodes.
    """

    #usually the number of edges in the matching is equal to the number of buyers
    return len(matching_edges) == len(buyers)


def find_constricted_set(
    pref_graph: networkx.Graph,
    sellers: list[int],
    buyers: list[int],
    matching: set[tuple[int, int]],) -> tuple[set[int], set[int]]:
    #gather all currently matched buyers

    """
    This function finds the constricted set from the preferred seller graph.
        preferred_graph: The preferred seller graph.
        sellers: The list of seller nodes.
        buyers: The list of buyer nodes.
        matching_edges: The set of matching edges.
    """
    mb = set()
    for _, b in matching:
        mb.add(b)
        
    #gather all currently unmatched buyers
    ub = []
    for b in buyers:
        #if the buyer is not in the matched buyers set, add it to the unmatched buyers set
        if b not in mb:
            ub.append(b)
    
    #if there are no unmatched buyers, return empty sets
    if not ub:
        return set(), set()

    #map each matched seller to their buyer
    ms = {}
    for s, b in matching:
        ms[s] = b
        
    #initialize reachable sets with unmatched buyers
    rb = set(ub)
    rs: set[int] = set()
    q = list(ub)

    #while the queue is not empty, continue the search
    #this is a breadth-first search algorithm to find the constricted set
    while q:
        b = q.pop(0)
        for s in pref_graph.neighbors(b):
            if s in rs:
                continue
            rs.add(s)
            match_b = ms.get(s)
            if match_b is not None and match_b not in rb:
                rb.add(match_b)
                #add the matched buyer to the queue to continue the search
                q.append(match_b)

    return rb, rs


def compute_price_increment(
    graph: networkx.Graph,
    prices: dict[int, float],
    constricted: set[int],
    overdemanded: set[int],) -> float:
    eps_list: list[float] = []

    """
    This function computes the price increment epsilon from the constricted set and overdemanded sellers.
        graph: The market graph.
        prices: The dictionary of seller prices.
        constricted_buyers: The set of constricted buyers.
        overdemanded_sellers: The set of overdemanded sellers.
    """
    #calculate the price increment epsilon
    for b in constricted:
        bcu = []
        for s in overdemanded:
            bcu.append(get_valuation(graph, s, b) - prices[s])
        
        bc = max(bcu)
        
        for s in graph.neighbors(b):
            #if the seller is in the overdemanded sellers set, skip it because it is already being considered
            if s in overdemanded:
                continue
            
            #calculate utility for current seller
            au = get_valuation(graph, s, b) - prices[s]
            
            #epsilon is the difference between best current and alternative utility
            e = bc - au
            
            if e > 1e-9:
                eps_list.append(e)

    if eps_list:
        return min(eps_list)

    return 1.0


def run_market_clearing(
    graph: networkx.Graph,
    sellers: list[int],
    buyers: list[int],
    prices: dict[int, float], ) -> tuple[list[RoundState], set[tuple[int, int]], dict[int, float], networkx.Graph]:
    rounds = []

    """
    This function runs the market clearing algorithm.
        graph: The market graph.
        sellers: The list of seller nodes.
        buyers: The list of buyer nodes.
        prices: The dictionary of seller prices.
    """

    while True:
        #build the graph based on buyers' preferred sellers
        pref_graph = build_preferred_seller_graph(graph, sellers, buyers, prices)
        
        #calculate maximum bipartite matching
        m_edges = maximum_matching_edges(pref_graph, sellers)
        
        #if matching is perfect, we have cleared the market
        if has_perfect_matching(m_edges, buyers):
            return rounds, m_edges, prices, pref_graph

        #find the constricted set of buyers and their corresponding overdemanded sellers
        constricted, overdemanded = find_constricted_set(pref_graph, sellers, buyers, m_edges)
        
        #if there are no constricted buyers or overdemanded sellers, fail
        if not constricted or not overdemanded:
            fail("Unable to identify a constricted set from the preferred-seller graph.")

        #Compute price increment for overdemanded sellers
        increment = compute_price_increment(graph, prices, constricted, overdemanded)
        
        #update prices and log state changes
        p_prev = dict(prices)
        for s in overdemanded:
            prices[s] += increment

        p_next = dict(prices)

        #logging eahc round per assignment
        rounds.append(
            RoundState(
                round_index = len(rounds) + 1,
                preferred_graph = pref_graph,
                matching_edges = m_edges,
                constricted_buyers = constricted,
                overdemanded_sellers = overdemanded,
                prices_before = p_prev,
                prices_after = p_next,
                price_increment = increment,
            )
        )


#formatting
def format_prices(price_data: dict[int, float]) -> str:
    #format the prices showing 2 decimal places
    parts = []
    for s, p in sorted(price_data.items()):
        parts.append(f"{s}:{p:.2f}")
        
    return "{" + ", ".join(parts) + "}"


#roundstate is a dataclass that stores the state of the market at each round
def print_round_summary(round_info: RoundState) -> None:
    #using f-string formatting to format the price increment to 2 decimal places
    print(f"Round {round_info.round_index}")
    print(f"\tPrices before: {format_prices(round_info.prices_before)}")
    
    print(f"\tMatching: {sorted(round_info.matching_edges)}")
    print(f"\tConstricted buyers: {sorted(round_info.constricted_buyers)}")
    print(f"\tOverdemanded sellers: {sorted(round_info.overdemanded_sellers)}")

    print(f"\tPrice increment: {round_info.price_increment:.2f}")
    print(f"\tPrices after: {format_prices(round_info.prices_after)}")


def print_final_summary(
    graph: networkx.Graph,
    matching: set[tuple[int, int]],
    prices: dict[int, float],) -> None:
    print("\nFinal market-clearing allocation")
    print(f"\tPrices: {format_prices(prices)}")

    #using f-string formatting to format the prices to 2 decimal places
    for s, b in sorted(matching):
        val = get_valuation(graph, s, b)
        u = val - prices[s]
        print(f" \tSeller {s} matched Buyer {b}) ")
        print(f"(valuation={val:.2f}, utility={u:.2f})")

#type hints for draw_preferred_graph - improves legibility
def draw_preferred_graph(
    pref_graph: networkx.Graph,
    sellers: list[int],
    buyers: list[int],
    matching: set[tuple[int, int]],
    plot_title: str,
    constricted: set[int] | None = None,
    overdemanded: set[int] | None = None) -> None:
    #initialize defaults
    """
    This function draws the preferred-seller graph and highlights the constricted buyers and overdemanded sellers.
        preferred_graph: The preferred-seller graph to draw.
        sellers: A list of seller nodes.
        buyers: A list of buyer nodes.
        matching_edges: A set of edges representing the matching.
        title: The title of the plot.
        constricted_buyers: A set of constricted buyers.
        overdemanded_sellers: A set of overdemanded sellers.
    """
    #if no constricted buyers or overdemanded sellers are provided, use empty sets
    if constricted is None:
        constricted = set()

    #we dont want buyers or sellers to be highlighted if they are not provided
    if overdemanded is None:
        overdemanded = set()

    pos: dict[int, tuple[float, float]] = {}

    #position sellers on the left column (x = 0.0)
    for s, y in zip(sellers, reversed(range(len(sellers)))):
        pos[s] = (0.0, float(y))
        #using tuple unpacking to assign x and y coordinates
        
    #position buyers on the right column (x = 2.0)
    for b, y in zip(buyers, reversed(range(len(buyers)))):
        pos[b] = (2.0, float(y))
        #using tuple unpacking to assign x and y coordinates

    #color coding for sellers - red for overdemanded sellers
    seller_colors = []
    for s in sellers:
        if s in overdemanded:
            seller_colors.append("#cc3311")
        else:
            seller_colors.append("#4477aa")
            
    #color coding for buyers - orange for constricted buyers
    buyer_colors = []
    for b in buyers:
        if b in constricted:
            buyer_colors.append("#ee7733")
        else:
            buyer_colors.append("#66ccee")
            
    #generating labels for each node
    lbls = {}
    for n in pref_graph.nodes():
        if n in sellers:
            lbls[n] = f"S{n}\nprice = {pref_graph.nodes[n]['price']:.2f}"
        else:
            lbls[n] = f"B{n}"

    #setup the plot
    matplotlib.pyplot.figure(figsize = (10, 6))
    
    #draw sellers - color coded for overdemanded sellers - red
    networkx.draw_networkx_nodes(pref_graph, pos, nodelist = sellers, node_shape = "s", node_size = 1800, node_color = seller_colors, edgecolors = "#1f1f1f")
    
    #draw buyers - color coded for constricted buyers - orange
    networkx.draw_networkx_nodes(pref_graph, pos, nodelist = buyers, node_shape = "o", node_size = 1800, node_color = buyer_colors, edgecolors = "#1f1f1f")

    #separate matched and unmatched edges
    m = []
    for e in pref_graph.edges():
        if normalize_edge(e) in matching:
            m.append(e)
            
    um = []
    for e in pref_graph.edges():
        if normalize_edge(e) not in matching:
            um.append(e)
            
    #draw edges; color coded for matched and unmatched
    #matched - green
    #unmatched - gray
    networkx.draw_networkx_edges(pref_graph, pos, edgelist = um, width = 1.5, edge_color = "#999999")
    networkx.draw_networkx_edges(pref_graph, pos, edgelist = m, width = 3.0, edge_color = "#117777")
    
    #draw labels
    networkx.draw_networkx_labels(pref_graph, pos, labels = lbls, font_size = 10, font_weight = "bold")

    #draw edge labels
    e_lbls = {}
    for s, b, data in pref_graph.edges(data = True):
        #rounding to nearest hundredth
        e_lbls[(s, b)] = f"v = {data['valuation']:.2f}\nu = {data['utility']:.2f}"
    networkx.draw_networkx_edge_labels(pref_graph, pos, edge_labels = e_lbls, font_size = 8)

    #set up matplotlib details
    matplotlib.pyplot.title(plot_title)
    matplotlib.pyplot.axis("off")
    matplotlib.pyplot.tight_layout()

#normalization of edges; formula: (left, right) if left < right else (right, left) because networkx stores edges as (left, right) or (right, left) depending on the order they were added
def normalize_edge(edge: tuple[int, int]) -> tuple[int, int]:
    left, right = edge

    #return the normalized edge
    if left < right:
        return (left, right)
    else:
        return (right, left)


#plot every round if interactive mode is on; plots final market clearing graph
#type hints are used for readability and maintainability
def maybe_plot(
    rounds: list[RoundState],
    final_graph: networkx.Graph,
    sellers: list[int],
    buyers: list[int],
    final_matching: set[tuple[int, int]],
    interactive: bool):

    """

        rounds: list[RoundState] - list of round states
        final_graph: networkx.Graph - final graph
        sellers: list[int] - list of sellers
        buyers: list[int] - list of buyers
        final_matching: set[tuple[int, int]] - final matching
        interactive: bool - whether interactive mode is on; triggered in terminal cmdl input

    """

    if interactive is True:
        #plot every round if interactive mode is on
        for round_info in rounds:
            draw_preferred_graph(round_info.preferred_graph, sellers, buyers, round_info.matching_edges, 
                                 plot_title = (f"Round {round_info.round_index}: preferred-seller graph " f"(+{round_info.price_increment:.2f} on {sorted(round_info.overdemanded_sellers)})"
                                 ), constricted = round_info.constricted_buyers, overdemanded = round_info.overdemanded_sellers,)

    #plot final cleared market
    draw_preferred_graph(final_graph, sellers, buyers, final_matching, plot_title = "The FINAL preferred-seller graph and market-clearing matching")
    matplotlib.pyplot.show()


def main():
    #parser for cmdl args
    cmd_args = parse_args()
    #reads the gml file
    data_graph, sellers, buyers, prices = read_market_graph(cmd_args.graph_path)
    #runs the market clearing algorithm
    rounds, final_matching, final_prices, final_graph = run_market_clearing(data_graph, sellers, buyers, prices)

    #prints the round summaries
    if cmd_args.interactive:
        for round_info in rounds:
            print_round_summary(round_info)

    #prints the final summary
    print_final_summary(data_graph, final_matching, final_prices)

    #plots the graphs
    if cmd_args.plot:
        maybe_plot(rounds, final_graph, sellers, buyers, final_matching, cmd_args.interactive)


if __name__ == "__main__":
    main()