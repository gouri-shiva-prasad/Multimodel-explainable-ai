from graphviz import Digraph
import os

def generate_system_diagram():
    # Initialize Digraph
    dot = Digraph('Multimodal_CVD_System', comment='System Architecture')
    dot.attr(rankdir='LR', size='12,8', dpi='300', fontname='Arial')

    # Define Node Styles
    dot.attr('node', shape='box', style='rounded,filled', fontname='Arial', fontsize='12')
    
    # 1. INPUT LAYER
    with dot.subgraph(name='cluster_input') as c:
        c.attr(style='filled', color='lightgrey', label='Input Data Sources')
        c.node('EHR', 'Tabular EHR Data\n(Cleveland, Framingham, Cardio)', fillcolor='#E3F2FD')
        c.node('ECG', 'ECG Images\n(12-Lead Scans)', fillcolor='#E3F2FD')

    # 2. PREPROCESSING NOVELTIY
    with dot.subgraph(name='cluster_prep') as c:
        c.attr(style='dashed', label='Advanced Preprocessing (Novelty)')
        c.node('ADASYN', 'Data Balancing\n(ADASYN)', fillcolor='#FFF3E0')
        c.node('CLAHE', 'Adaptive Enhancement\n(CLAHE)', fillcolor='#FFF3E0')

    # 3. MODELING LAYER
    with dot.subgraph(name='cluster_models') as c:
        c.attr(style='filled', color='#F5F5F5', label='AI Core')
        c.node('OPTUNA', 'Hyperparameter Tuning\nBy Bayesian Optuna', shape='hexagon', fillcolor='#E8F5E9')
        c.node('RF', 'EHR Model\n(Random Forest)', fillcolor='#C8E6C9')
        c.node('CNN', 'ECG Model\n(Deep CNN)', fillcolor='#C8E6C9')

    # 4. EXPLAINABILITY LAYER
    with dot.subgraph(name='cluster_xai') as c:
        c.attr(style='dotted', label='Explainable AI (XAI)')
        c.node('SHAP', 'SHAP Analysis\n(Feature Impact)', fillcolor='#FFEBEE')
        c.node('GRAD', 'Grad-CAM\n(Visual Heatmap)', fillcolor='#FFEBEE')

    # 5. OUTPUT LAYER
    dot.node('FUSION', 'Multimodal Fusion\n(Weighted Ensemble)', shape='star', style='filled', fillcolor='#FFD54F')
    dot.node('RESULT', 'Final Risk Prediction\n(High/Med/Low)', shape='doubleoctagon', fillcolor='#FFCA28')

    # EDGES (Connections)
    # EHR Path
    dot.edge('EHR', 'ADASYN')
    dot.edge('ADASYN', 'RF')
    dot.edge('OPTUNA', 'RF', style='dashed')
    
    # ECG Path
    dot.edge('ECG', 'CLAHE')
    dot.edge('CLAHE', 'CNN')

    # Predictions to XAI
    dot.edge('RF', 'SHAP')
    dot.edge('CNN', 'GRAD')

    # Fusion
    dot.edge('RF', 'FUSION', label='Prob(EHR)')
    dot.edge('CNN', 'FUSION', label='Prob(ECG)')
    dot.edge('FUSION', 'RESULT')

    # Save
    output_path = 'system_architecture_diagram'
    try:
        dot.render(output_path, format='png', cleanup=True)
        print(f"✅ Diagram generated successfully at: {os.path.abspath(output_path + '.png')}")
    except Exception as e:
        print(f"❌ Error rendering diagram: {e}")
        print("Note: You need Graphviz installed on your OS for rendering. If this fails, use the Mermaid code provided below.")

if __name__ == '__main__':
    generate_system_diagram()
