# -*- coding: utf-8 -*-
"""
==================================================================
STEP 5 & 6: PREDICTION & RECOMMENDATION ENGINE
==================================================================
This module provides:
1. Prediction function - Predicts placement and salary
2. Recommendation engine - Provides personalized improvement tips

Functions:
- predict_placement() - Predicts placement status and probability
- get_recommendations() - Generates personalized improvement tips
- calculate_readiness_score() - Calculates overall readiness

==================================================================
"""

import numpy as np
import pandas as pd
import pickle
import os


# ====================================================================
# LOAD PREPROCESSING OBJECTS
# ====================================================================

def load_preprocessing_objects():
    """
    Load scaler and encoders from pickle files.
    
    Returns:
    --------
    scaler : StandardScaler
        Fitted scaler for feature normalization
    encoders : dict
        Dictionary of LabelEncoders for categorical variables
    feature_columns : list
        List of feature column names
    """
    try:
        with open("scaler.pkl", "rb") as f:
            scaler = pickle.load(f)
        
        with open("encoders.pkl", "rb") as f:
            encoders = pickle.load(f)
        
        with open("feature_columns.pkl", "rb") as f:
            feature_columns = pickle.load(f)
        
        print("[✓] Preprocessing objects loaded successfully!")
        
        return scaler, encoders, feature_columns
    
    except FileNotFoundError as e:
        raise FileNotFoundError(
            f"Could not find preprocessing objects: {e}\n"
            "Please run 'python preprocess.py' first!"
        )


def load_model():
    """
    Load trained model from pickle file.
    
    Returns:
    --------
    model : sklearn model
        Trained machine learning model
    """
    try:
        with open("best_model.pkl", "rb") as f:
            model = pickle.load(f)
        
        print("[✓] Model loaded successfully!")
        return model
    
    except FileNotFoundError as e:
        raise FileNotFoundError(
            f"Could not find model file: {e}\n"
            "Please run 'python model.py' first!"
        )


# ====================================================================
# PREDICTION FUNCTION
# ====================================================================

def predict_placement(user_input, model, scaler, encoders, feature_columns):
    """
    Predict placement status and probability for a student.
    
    Parameters:
    -----------
    user_input : dict
        Dictionary with student information containing keys:
        - Age, Gender, 10th_Percentage, 12th_Percentage,
        - Graduation_Percentage, Stream, Technical_Skills,
        - Communication_Skills, Internships, Projects,
        - Certifications, Aptitude_Score
    
    model : sklearn model
        Trained classification model
    
    scaler : StandardScaler
        Fitted scaler for feature normalization
    
    encoders : dict
        Dictionary with LabelEncoders for categorical variables
    
    feature_columns : list
        List of feature column names
    
    Returns:
    --------
    prediction : dict
        Dictionary containing:
        - 'placement_probability': Float between 0 and 1
        - 'placement_status': "Placed" or "Not Placed"
        - 'confidence': "High", "Medium", or "Low"
    """
    
    try:
        # Create DataFrame from user input
        df = pd.DataFrame([user_input])[feature_columns]
        
        # Encode categorical variables
        for col in ["Gender", "Stream"]:
            if col in df.columns:
                le = encoders[col]
                value = df[col].values[0]
                
                # Validate that the value exists in encoder
                if value not in le.classes_:
                    raise ValueError(
                        f"Invalid value '{value}' for '{col}'. "
                        f"Accepted values: {list(le.classes_)}"
                    )
                
                df[col] = le.transform(df[col].astype(str))
        
        # Scale features
        X_scaled = scaler.transform(df)
        
        # Make prediction
        placement_probability = float(model.predict_proba(X_scaled)[0][1])
        placement_status = "Placed" if placement_probability >= 0.5 else "Not Placed"
        
        # Determine confidence level
        if placement_probability >= 0.75 or placement_probability <= 0.25:
            confidence = "High"
        elif placement_probability >= 0.60 or placement_probability <= 0.40:
            confidence = "Medium"
        else:
            confidence = "Low"
        
        prediction = {
            "placement_probability": round(placement_probability, 4),
            "placement_status": placement_status,
            "confidence": confidence,
        }
        
        return prediction
    
    except Exception as e:
        raise ValueError(f"Prediction error: {str(e)}")


# ====================================================================
# RECOMMENDATION ENGINE
# ====================================================================

def get_recommendations(user_input):
    """
    Generate personalized improvement recommendations based on student profile.
    
    Parameters:
    -----------
    user_input : dict
        Dictionary with student information
    
    Returns:
    --------
    recommendations : dict
        Dictionary containing:
        - 'improvement_tips': List of improvement suggestions
        - 'career_domains': List of suggested career domains
        - 'priority_score': Overall readiness score (0-100)
    """
    
    # Extract scores
    tech_skills = user_input.get("Technical_Skills", 5)
    comm_skills = user_input.get("Communication_Skills", 5)
    aptitude = user_input.get("Aptitude_Score", 50)
    internships = user_input.get("Internships", 0)
    projects = user_input.get("Projects", 0)
    certifications = user_input.get("Certifications", 0)
    graduation_pct = user_input.get("Graduation_Percentage", 60)
    stream = user_input.get("Stream", "Science")
    
    # ====================================================================
    # IMPROVEMENT TIPS
    # ====================================================================
    
    tips = []
    
    # Communication Skills Tips
    if comm_skills < 4:
        tips.append(
            "[CRITICAL] Communication is critically weak. "
            "Enroll in public speaking courses (Toastmasters), "
            "practice group discussions daily, and watch English podcasts."
        )
    elif comm_skills < 6:
        tips.append(
            "[IMPORTANT] Strengthen communication skills: "
            "Join debate clubs, practice mock interviews, "
            "present projects in front of audience."
        )
    elif comm_skills < 8:
        tips.append(
            "[GOOD] Your communication is strong! "
            "Fine-tune with professional email writing and "
            "leadership development workshops."
        )
    else:
        tips.append(
            "[EXCELLENT] Excellent communication skills! "
            "Consider mentoring juniors or leading technical talks."
        )
    
    # Technical Skills Tips
    if tech_skills < 4:
        tips.append(
            "[CRITICAL] Technical skills need urgent improvement. "
            "Start with fundamentals: LeetCode, HackerRank, freeCodeCamp. "
            "Dedicate 2+ hours daily to coding practice."
        )
    elif tech_skills < 6:
        tips.append(
            "[IMPORTANT] Strengthen technical foundations: "
            "Solve DSA problems, build mini-projects, "
            "earn domain-specific certifications."
        )
    elif tech_skills < 8:
        tips.append(
            "[GOOD] Solid technical base! "
            "Level up with system design, advanced DSA, "
            "or cloud certifications (AWS, Azure, GCP)."
        )
    else:
        tips.append(
            "[EXCELLENT] Strong technical skills! "
            "Consider contributing to open-source or "
            "developing your own product."
        )
    
    # Aptitude Score Tips
    if aptitude < 40:
        tips.append(
            "[CRITICAL] Aptitude score is low. "
            "Practice quantitative reasoning and verbal ability daily. "
            "Use IndiaBix, PrepInsta, or Unacademy for targeted practice."
        )
    elif aptitude < 60:
        tips.append(
            "[IMPORTANT] Improve aptitude with daily timed mock tests. "
            "Focus on speed and accuracy. Allocate 45 minutes daily."
        )
    elif aptitude < 75:
        tips.append(
            "[GOOD] Good aptitude! Practice competitive-level tests "
            "to improve speed and accuracy further."
        )
    else:
        tips.append(
            "[EXCELLENT] Excellent aptitude! "
            "You're well-prepared for placement interviews."
        )
    
    # Internships Tips
    if internships == 0:
        tips.append(
            "[IMPORTANT] No internship experience yet! "
            "Apply immediately on Internshala, LinkedIn, or your college portal. "
            "Even a 1-month internship adds significant value."
        )
    elif internships == 1:
        tips.append(
            "[GOOD] One internship completed! "
            "Apply for a second internship to strengthen your resume. "
            "Diverse experiences are highly valued."
        )
    else:
        tips.append(
            "[EXCELLENT] Multiple internships! "
            "You have great practical experience. "
            "Document learning and achievements from each one."
        )
    
    # Projects Tips
    if projects == 0:
        tips.append(
            "[IMPORTANT] Build projects now! "
            "Create 2-3 personal projects, document them, "
            "and host on GitHub. Recruiters value hands-on work."
        )
    elif projects <= 2:
        tips.append(
            "[GOOD] You have some projects. "
            "Add more targeted projects in your preferred domain. "
            "Deploy them online for visibility."
        )
    else:
        tips.append(
            "[EXCELLENT] Good project portfolio! "
            "Showcase your best work in interviews. "
            "Highlight your contributions and learning."
        )
    
    # Certifications Tips
    if certifications == 0:
        tips.append(
            "[IMPORTANT] Earn industry certifications! "
            "Choose from: AWS, Google Cloud, Azure, "
            "Coursera specializations, or NPTEL. "
            "At least one certification is crucial."
        )
    elif certifications == 1:
        tips.append(
            "[GOOD] One certification earned! "
            "Consider another complementary certification "
            "to strengthen your profile."
        )
    else:
        tips.append(
            "[EXCELLENT] Multiple certifications! "
            "Your credentials are impressive. Highlight these in interviews."
        )
    
    # Academic Performance Tips
    if graduation_pct < 55:
        tips.append(
            "[CRITICAL] Graduation percentage is concerning. "
            "Focus on clearing backlogs and improving CGPA immediately. "
            "This is crucial for placement eligibility."
        )
    elif graduation_pct < 60:
        tips.append(
            "[IMPORTANT] Graduation percentage is below average. "
            "Try to improve it further through upcoming exams or projects."
        )
    elif graduation_pct < 70:
        tips.append(
            "[GOOD] Graduation percentage is satisfactory. "
            "Maintaining current academic performance is important."
        )
    else:
        tips.append(
            "[EXCELLENT] Excellent academic performance! "
            "This is a strong point in your profile."
        )
    
    # ====================================================================
    # CAREER DOMAINS
    # ====================================================================
    
    domains = []
    
    # Science stream options
    if stream == "Science":
        if tech_skills >= 7:
            domains.extend([
                "Software Development",
                "Data Science & Machine Learning",
                "Cybersecurity",
                "Cloud Computing",
            ])
        elif tech_skills >= 5:
            domains.extend([
                "IT Consulting",
                "Web Development",
                "DevOps Engineering",
                "Cloud Computing",
            ])
        else:
            domains.extend([
                "IT Support",
                "Testing (QA)",
                "Technical Writing",
            ])
    
    # Commerce stream options
    elif stream == "Commerce":
        domains.extend([
            "Business Analysis",
            "Finance & Banking",
            "Digital Marketing",
            "Product Management",
            "Operations Management",
        ])
    
    # Arts stream options
    else:
        domains.extend([
            "UX/UI Design",
            "Content Strategy",
            "Human Resources",
            "EdTech",
            "Publishing & Media",
        ])
    
    # Soft skills based domains
    if comm_skills >= 7:
        domains.extend([
            "Sales & Business Development",
            "Corporate Training",
            "Public Relations & Communications",
        ])
    
    # Analytical/High aptitude domains
    if aptitude >= 70:
        domains.extend([
            "Management Consulting",
            "Investment Banking",
            "Research & Development",
        ])
    
    # Specialized combinations
    if tech_skills >= 7 and aptitude >= 65:
        if "Quantitative Finance" not in domains:
            domains.insert(0, "Quantitative Finance")
    
    # Remove duplicates and limit to top 8
    unique_domains = list(dict.fromkeys(domains))[:8]
    
    if not unique_domains:
        unique_domains = ["IT Industry", "Administration", "Customer Relations"]
    
    # ====================================================================
    # READINESS SCORE (0-100)
    # ====================================================================
    
    readiness_score = int(np.clip(
        (tech_skills / 10) * 25 +           # Technical skills: 25%
        (comm_skills / 10) * 20 +           # Communication: 20%
        (aptitude / 100) * 20 +             # Aptitude: 20%
        min(internships / 2, 1) * 15 +      # Internships: 15%
        min(projects / 4, 1) * 10 +         # Projects: 10%
        min(certifications / 2, 1) * 5 +    # Certifications: 5%
        ((graduation_pct - 40) / 60) * 5,   # Academics: 5%
        0, 100
    ))
    
    # ====================================================================
    # RETURN RECOMMENDATIONS
    # ====================================================================
    
    recommendations = {
        "improvement_tips": tips,
        "career_domains": unique_domains,
        "readiness_score": readiness_score,
    }
    
    return recommendations


def calculate_readiness_score(user_input):
    """
    Calculate overall readiness score (0-100).
    
    Parameters:
    -----------
    user_input : dict
        Student profile dictionary
    
    Returns:
    --------
    score : int
        Readiness score from 0 to 100
    """
    tech = user_input.get("Technical_Skills", 5)
    comm = user_input.get("Communication_Skills", 5)
    apt = user_input.get("Aptitude_Score", 50)
    intern = user_input.get("Internships", 0)
    proj = user_input.get("Projects", 0)
    cert = user_input.get("Certifications", 0)
    grad = user_input.get("Graduation_Percentage", 60)
    
    score = int(np.clip(
        (tech / 10) * 25 +
        (comm / 10) * 20 +
        (apt / 100) * 20 +
        min(intern / 2, 1) * 15 +
        min(proj / 4, 1) * 10 +
        min(cert / 2, 1) * 5 +
        ((grad - 40) / 60) * 5,
        0, 100
    ))
    
    return score


# ====================================================================
# TEST FUNCTION
# ====================================================================

def test_prediction():
    """
    Test the prediction system with sample data.
    """
    print("\n" + "="*70)
    print("TESTING PREDICTION & RECOMMENDATION SYSTEM")
    print("="*70 + "\n")
    
    # Load model and preprocessing objects
    print("[*] Loading model and preprocessing objects...")
    scaler, encoders, feature_columns = load_preprocessing_objects()
    model = load_model()
    print("[✓] All objects loaded!\n")
    
    # Sample student profiles
    test_profiles = [
        {
            "Age": 22,
            "Gender": "Male",
            "10th_Percentage": 85,
            "12th_Percentage": 82,
            "Graduation_Percentage": 80,
            "Stream": "Science",
            "Technical_Skills": 8,
            "Communication_Skills": 7,
            "Internships": 2,
            "Projects": 3,
            "Certifications": 2,
            "Aptitude_Score": 75,
        },
        {
            "Age": 22,
            "Gender": "Female",
            "10th_Percentage": 65,
            "12th_Percentage": 63,
            "Graduation_Percentage": 60,
            "Stream": "Commerce",
            "Technical_Skills": 5,
            "Communication_Skills": 6,
            "Internships": 0,
            "Projects": 1,
            "Certifications": 0,
            "Aptitude_Score": 55,
        },
    ]
    
    for idx, profile in enumerate(test_profiles, 1):
        print(f"\n{'='*70}")
        print(f"STUDENT PROFILE {idx}")
        print(f"{'='*70}\n")
        
        # Make prediction
        print("[*] Making prediction...")
        prediction = predict_placement(profile, model, scaler, encoders, feature_columns)
        
        print(f"    Placement Status: {prediction['placement_status']}")
        print(f"    Probability: {prediction['placement_probability']:.2%}")
        print(f"    Confidence: {prediction['confidence']}\n")
        
        # Get recommendations
        print("[*] Generating recommendations...")
        recommendations = get_recommendations(profile)
        
        print(f"    Readiness Score: {recommendations['readiness_score']}/100\n")
        
        print("    Suggested Career Domains:")
        for domain in recommendations['career_domains'][:5]:
            print(f"        • {domain}")
        
        print("\n    Improvement Tips:")
        for tip in recommendations['improvement_tips'][:3]:
            print(f"        • {tip}\n")


if __name__ == "__main__":
    test_prediction()
