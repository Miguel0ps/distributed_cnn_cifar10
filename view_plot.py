import pandas as pd
import matplotlib.pyplot as plt
import os

def main():
    csv_file = 'training_metrics200.csv'
    
    # --- CONFIGURACIÓN DE ESCALA ---
    # Cambia este valor: 10, 50, 100 o el que prefieras
    intervalo = 10
    # -------------------------------

    if os.path.exists(csv_file):
        df = pd.read_csv(csv_file)
        
        # Filtramos los datos: seleccionamos una fila cada 'intervalo'
        df_filtrado = df.iloc[::intervalo, :]

        plt.figure(figsize=(10, 6))

        # 1. Graficamos Accuracy en AZUL
        plt.plot(df_filtrado['epoch'], df_filtrado['accuracy'], 
                 marker='o',          # Punto circular
                 linestyle='-',       # Línea continua
                 markersize=4, 
                 color='blue',        # Color azul
                 label=f'Accuracy')

        # 2. Graficamos Loss en ROJO
        plt.plot(df_filtrado['epoch'], df_filtrado['loss'], 
                 marker='s',          # Punto cuadrado (square) para diferenciarlo
                 linestyle='-', 
                 markersize=4, 
                 color='red',         # Color rojo
                 label=f'Loss')

        plt.title(f'Curvas de Entrenamiento (Muestreo: cada {intervalo} épocas)')
        plt.xlabel('Época')
        plt.ylabel('Valor (Accuracy / Loss)')
        
        # Si prefieres forzar los números del eje X, descomenta la siguiente línea:
        # plt.xticks(df_filtrado['epoch'], rotation=45) 
        
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.legend()
        plt.tight_layout()
        plt.show()
        
    else:
        print(f"No se encontró el archivo {csv_file}")

if __name__ == "__main__":
    main()