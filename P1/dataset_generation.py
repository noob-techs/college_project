# -*- coding: utf-8 -*-
"""
==================================================================
STEP 1: DATASET GENERATION
==================================================================
This script generates a realistic synthetic dataset for the Career
Placement Forecasting System with 1200 student records.

The dataset includes:
- Personal information (Name, Age, Gender, Stream)
- Academic scores (10th, 12th, Graduation percentages)
- Skills and experience (Technical, Communication, Internships, etc.)
- Target variable (Placement Status and Salary)

Run: python dataset_generation.py
==================================================================
"""

import numpy as np
import pandas as pd
import random
import os

def generate_placement_dataset(n_records=1200, random_seed=42):
    """
    Generate a realistic synthetic student placement dataset.
    
    Parameters:
    -----------
    n_records : int
        Number of student records to generate (default: 1200)
    random_seed : int
        Random seed for reproducibility (default: 42)
    
    Returns:
    --------
    pd.DataFrame
        DataFrame with student data
    """
    
    # Set random seeds for reproducibility
    np.random.seed(random_seed)
    random.seed(random_seed)
    
    print("[*] Generating synthetic dataset with {} records...".format(n_records))
    
    # ====================================================================
    # NAMES DATABASE
    # ====================================================================
    first_names = [
        "Aarav", "Vivaan", "Aditya", "Priya", "Ananya", "Divya", "Rahul", 
        "Rohit", "Sneha", "Pooja", "Riya", "Neha", "Kavya", "Shreya", 
        "Meera", "Arjun", "Sai", "Reyansh", "Ayaan", "Krishna", "Anjali", 
        "Swati", "Sunita", "Yash", "Raj", "Kunal", "Varun", "Harsh", 
        "Dhruv", "Shivam", "Simran", "Tanya", "Kritika", "Nidhi", "Preeti",
    ]
    
    last_names = [
        "Sharma", "Verma", "Singh", "Kumar", "Patel", "Gupta", "Mehta", 
        "Shah", "Joshi", "Nair", "Reddy", "Rao", "Iyer", "Pillai", 
        "Menon", "Bose", "Das", "Ghosh", "Mukherjee", "Kapoor", "Malhotra", 
        "Chopra", "Arora", "Sinha", "Mishra", "Tiwari", "Pandey", "Dubey",
    ]
    
    # ====================================================================
    # HELPER FUNCTIONS
    # ====================================================================
    
    def generate_academic_scores(stream):
        """
        Generate realistic academic scores based on stream.
        Different streams have different score distributions.
        """
        if stream == "Science":
            # Science students typically score higher
            score_10th = round(np.clip(np.random.normal(72, 12), 40, 99), 2)
            score_12th = round(np.clip(np.random.normal(70, 13), 40, 99), 2)
            score_grad = round(np.clip(np.random.normal(68, 14), 40, 99), 2)
        elif stream == "Commerce":
            # Commerce students moderately high scores
            score_10th = round(np.clip(np.random.normal(70, 11), 40, 99), 2)
            score_12th = round(np.clip(np.random.normal(68, 12), 40, 99), 2)
            score_grad = round(np.clip(np.random.normal(66, 13), 40, 99), 2)
        else:  # Arts
            # Arts students more variable scores
            score_10th = round(np.clip(np.random.normal(65, 13), 40, 99), 2)
            score_12th = round(np.clip(np.random.normal(63, 14), 40, 99), 2)
            score_grad = round(np.clip(np.random.normal(61, 15), 40, 99), 2)
        
        return score_10th, score_12th, score_grad
    
    def calculate_placement_probability(row):
        """
        Calculate placement probability using logistic function.
        Considers all student attributes to create realistic outcomes.
        """
        # Start with base score
        score = 0
        
        # Academic performance (most important)
        score += (row["Graduation_Percentage"] - 50) * 0.8
        
        # Skills matter significantly
        score += (row["Technical_Skills"] - 5) * 4
        score += (row["Communication_Skills"] - 5) * 3
        
        # Aptitude is important
        score += (row["Aptitude_Score"] - 50) * 0.3
        
        # Experience weights
        score += row["Internships"] * 5
        score += row["Projects"] * 3
        score += row["Certifications"] * 2
        
        # Science stream students have slight advantage
        if row["Stream"] == "Science":
            score += 5
        
        # Convert score to probability using logistic function
        # This ensures probability is between 0 and 1
        probability = float(np.clip(1 / (1 + np.exp(-score * 0.05)), 0.05, 0.95))
        
        return probability
    
    # ====================================================================
    # GENERATE RECORDS
    # ====================================================================
    
    records = []
    
    for _ in range(n_records):
        # Stream (Science: 55%, Commerce: 30%, Arts: 15%)
        stream = random.choices(
            ["Science", "Commerce", "Arts"], 
            weights=[0.55, 0.30, 0.15]
        )[0]
        
        # Basic demographics
        age = random.randint(20, 26)
        gender = random.choices(["Male", "Female"], weights=[0.55, 0.45])[0]
        
        # Academic scores
        score_10th, score_12th, score_grad = generate_academic_scores(stream)
        
        # Skills (1-10 scale)
        technical_skills = random.randint(1, 10)
        communication_skills = random.randint(1, 10)
        
        # Experience counts
        internships = random.choices(
            [0, 1, 2, 3], 
            weights=[0.35, 0.40, 0.18, 0.07]
        )[0]
        
        projects = random.choices(
            [0, 1, 2, 3, 4, 5], 
            weights=[0.15, 0.25, 0.28, 0.18, 0.09, 0.05]
        )[0]
        
        certifications = random.choices(
            [0, 1, 2, 3, 4], 
            weights=[0.25, 0.35, 0.25, 0.10, 0.05]
        )[0]
        
        # Aptitude score (1-100)
        aptitude_score = random.randint(20, 100)
        
        # Create row
        row = {
            "Name": f"{random.choice(first_names)} {random.choice(last_names)}",
            "Age": age,
            "Gender": gender,
            "10th_Percentage": score_10th,
            "12th_Percentage": score_12th,
            "Graduation_Percentage": score_grad,
            "Stream": stream,
            "Technical_Skills": technical_skills,
            "Communication_Skills": communication_skills,
            "Internships": internships,
            "Projects": projects,
            "Certifications": certifications,
            "Aptitude_Score": aptitude_score,
        }
        
        # Determine placement status using probability
        placement_probability = calculate_placement_probability(row)
        is_placed = np.random.binomial(1, placement_probability)
        
        row["Placement_Status"] = "Placed" if is_placed else "Not Placed"
        
        # Generate salary only for placed students
        if is_placed:
            # Salary model: base + graduation impact + skills impact + experience
            salary = 3.0  # Base salary in LPA
            salary += (score_grad - 60) * 0.05  # Graduation percentage effect
            salary += technical_skills * 0.4  # Technical skills premium
            salary += communication_skills * 0.2  # Communication skills premium
            salary += internships * 0.5  # Internship experience
            salary += aptitude_score * 0.02  # Aptitude factor
            salary += np.random.normal(0, 0.8)  # Random variation
            
            # Ensure salary is in realistic range
            row["Salary_LPA"] = round(float(np.clip(salary, 2.5, 25.0)), 2)
        else:
            # No salary for non-placed students
            row["Salary_LPA"] = np.nan
        
        records.append(row)
    
    # ====================================================================
    # CREATE DATAFRAME
    # ====================================================================
    
    df = pd.DataFrame(records)
    
    print("[✓] Dataset generated successfully!")
    print(f"    Shape: {df.shape}")
    print(f"    Placement Rate: {(df['Placement_Status'] == 'Placed').mean() * 100:.2f}%")
    
    return df


def save_dataset(df, filename="dataset.csv"):
    """
    Save dataset to CSV file.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame to save
    filename : str
        Output filename (default: "dataset.csv")
    """
    df.to_csv(filename, index=False)
    print(f"[✓] Dataset saved to '{filename}'")
    print(f"    First few rows:")
    print(df.head())


if __name__ == "__main__":
    # Generate dataset
    dataset = generate_placement_dataset(n_records=1200, random_seed=42)
    
    # Save to CSV
    save_dataset(dataset, filename="dataset.csv")
    
    print("\n" + "="*60)
    print("DATASET GENERATION COMPLETE")
    print("="*60)
    print("Next step: Run 'python preprocess.py' to preprocess the data")
