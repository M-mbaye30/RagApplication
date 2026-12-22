import json
import networkx as nx

# 1. On initialise un graphe dirigé (les relations ont un sens)
G = nx.DiGraph()

# 2. On lit notre fichier de triplets
with open("triplets.jsonl", "r") as f:
    for line in f:
        data = json.loads(line)
        for triplet in data.get("triplets", []):
            sujet = triplet["sujet"]
            objet = triplet["objet"]
            relation = triplet["relation"]
            
            # 3. On ajoute les nœuds (avec leur type)
            G.add_node(sujet, type=triplet.get("type_sujet"))
            G.add_node(objet, type=triplet.get("type_objet"))
            
            # 4. On crée le lien entre eux
            G.add_edge(sujet, objet, label=relation)

print(f"Graphe construit avec {G.number_of_nodes()} nœuds et {G.number_of_edges()} relations.")
# 5. On sauvegarde le graphe au format JSON (compatible avec Neo4j)
with open("graph.json", "w", encoding="utf-8") as f:
    json.dump(nx.node_link_data(G, edges="edges"), f, ensure_ascii=False, indent=2)

    
