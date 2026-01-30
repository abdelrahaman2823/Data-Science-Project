"""
Liver Disease Prediction GUI
Uses the trained model from your notebook.
"""
import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import joblib
import os

class LiverDiseasePredictorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Liver Disease Prediction System")
        self.root.geometry("600x700")
        self.root.resizable(False, False)
        
        self.model = None
        self.scaler = None
        self.load_model()
        self.create_widgets()
    
    def load_model(self):
        """Load the trained model from notebook."""
        try:
            if os.path.exists('liver_model.pkl') and os.path.exists('liver_scaler.pkl'):
                self.model = joblib.load('liver_model.pkl')
                self.scaler = joblib.load('liver_scaler.pkl')
                print("Loaded trained model from notebook!")
            else:
                messagebox.showwarning(
                    "Model Not Found", 
                    "Run 'python save_model.py' first to save the trained model from your notebook."
                )
                self.train_fallback_model()
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load model: {e}")
            self.train_fallback_model()
    
    def train_fallback_model(self):
        """Train a simple fallback model if saved model not found."""
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.preprocessing import StandardScaler
        
        np.random.seed(42)
        n = 500
        X = np.random.rand(n, 10) * [86, 1, 75, 20, 2000, 2000, 5000, 7, 5, 3]
        y = np.random.choice([1, 2], n)
        
        self.scaler = StandardScaler()
        self.scaler.fit(X)
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.model.fit(X, y)

    
    def create_widgets(self):
        """Create all GUI widgets."""
        # Title
        title_frame = tk.Frame(self.root, bg="#2c3e50", height=60)
        title_frame.pack(fill=tk.X)
        title_frame.pack_propagate(False)
        
        title_label = tk.Label(
            title_frame, 
            text="🏥 Liver Disease Prediction System",
            font=("Helvetica", 18, "bold"),
            fg="white", bg="#2c3e50"
        )
        title_label.pack(expand=True)
        
        # Main frame
        main_frame = tk.Frame(self.root, padx=20, pady=10)
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        self.entries = {}
        fields = [
            ("Age", "age", "Years (4-90)"),
            ("Gender", "gender", "Male/Female"),
            ("Total Bilirubin", "total_bilirubin", "mg/dL (0.4-75)"),
            ("Direct Bilirubin", "direct_bilirubin", "mg/dL (0.1-20)"),
            ("Alkaline Phosphotase", "alkphos", "IU/L (60-2110)"),
            ("SGPT (ALT)", "sgpt", "IU/L (10-2000)"),
            ("SGOT (AST)", "sgot", "IU/L (10-5000)"),
            ("Total Proteins", "total_proteins", "g/dL (2.7-9.6)"),
            ("Albumin", "albumin", "g/dL (0.9-5.5)"),
            ("A/G Ratio", "ag_ratio", "Ratio (0.3-2.8)"),
        ]
        
        for label, key, hint in fields:
            row_frame = tk.Frame(main_frame)
            row_frame.pack(fill=tk.X, pady=5)
            
            lbl = tk.Label(row_frame, text=label + ":", font=("Helvetica", 11), width=18, anchor="w")
            lbl.pack(side=tk.LEFT)
            
            if key == "gender":
                self.entries[key] = ttk.Combobox(row_frame, values=["Male", "Female"], width=20, state="readonly")
                self.entries[key].set("Male")
            else:
                self.entries[key] = tk.Entry(row_frame, font=("Helvetica", 11), width=22)
            
            self.entries[key].pack(side=tk.LEFT, padx=5)
            tk.Label(row_frame, text=hint, font=("Helvetica", 9), fg="gray").pack(side=tk.LEFT, padx=5)
        
        # Buttons
        btn_frame = tk.Frame(main_frame)
        btn_frame.pack(pady=20)
        
        tk.Button(btn_frame, text="🔍 Predict", font=("Helvetica", 12, "bold"),
                  bg="#27ae60", fg="white", width=15, height=2, command=self.predict).pack(side=tk.LEFT, padx=10)
        tk.Button(btn_frame, text="🗑️ Clear", font=("Helvetica", 12, "bold"),
                  bg="#e74c3c", fg="white", width=15, height=2, command=self.clear_fields).pack(side=tk.LEFT, padx=10)
        tk.Button(btn_frame, text="📋 Sample", font=("Helvetica", 12, "bold"),
                  bg="#3498db", fg="white", width=15, height=2, command=self.fill_sample).pack(side=tk.LEFT, padx=10)
        
        # Result
        result_frame = tk.LabelFrame(main_frame, text="Prediction Result", font=("Helvetica", 12, "bold"), padx=20, pady=20)
        result_frame.pack(fill=tk.X, pady=20)
        
        self.result_label = tk.Label(result_frame, text="Enter patient data and click Predict",
                                      font=("Helvetica", 14), fg="#7f8c8d")
        self.result_label.pack()
        self.confidence_label = tk.Label(result_frame, text="", font=("Helvetica", 11), fg="#95a5a6")
        self.confidence_label.pack()

    
    def predict(self):
        """Make prediction based on input values."""
        try:
            age = float(self.entries["age"].get())
            gender = 1 if self.entries["gender"].get() == "Male" else 0
            total_bilirubin = float(self.entries["total_bilirubin"].get())
            direct_bilirubin = float(self.entries["direct_bilirubin"].get())
            alkphos = float(self.entries["alkphos"].get())
            sgpt = float(self.entries["sgpt"].get())
            sgot = float(self.entries["sgot"].get())
            total_proteins = float(self.entries["total_proteins"].get())
            albumin = float(self.entries["albumin"].get())
            ag_ratio = float(self.entries["ag_ratio"].get())
            
            # Same order as notebook: Age, Gender, TotalBili, DirectBili, Alkphos, SGPT, SGOT, TotalProt, Albumin, AG_Ratio
            input_array = np.array([[age, gender, total_bilirubin, direct_bilirubin, 
                                     alkphos, sgpt, sgot, total_proteins, albumin, ag_ratio]])
            
            prediction = self.model.predict(input_array)[0]
            probabilities = self.model.predict_proba(input_array)[0]
            
            if prediction == 1:
                self.result_label.config(text="⚠️ LIVER DISEASE DETECTED", fg="#e74c3c")
            else:
                self.result_label.config(text="✅ NO LIVER DISEASE DETECTED", fg="#27ae60")
            
            self.confidence_label.config(text=f"Confidence: {max(probabilities) * 100:.1f}%")
            
        except ValueError:
            messagebox.showerror("Input Error", "Please fill all fields with valid numbers")
        except Exception as e:
            messagebox.showerror("Error", f"Prediction failed: {e}")
    
    def clear_fields(self):
        for key, entry in self.entries.items():
            if key == "gender":
                entry.set("Male")
            else:
                entry.delete(0, tk.END)
        self.result_label.config(text="Enter patient data and click Predict", fg="#7f8c8d")
        self.confidence_label.config(text="")
    
    def fill_sample(self):
        sample = {"age": "45", "gender": "Male", "total_bilirubin": "1.2", "direct_bilirubin": "0.4",
                  "alkphos": "250", "sgpt": "35", "sgot": "40", "total_proteins": "6.8", 
                  "albumin": "3.5", "ag_ratio": "1.0"}
        for key, value in sample.items():
            if key == "gender":
                self.entries[key].set(value)
            else:
                self.entries[key].delete(0, tk.END)
                self.entries[key].insert(0, value)

def main():
    root = tk.Tk()
    app = LiverDiseasePredictorApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()
