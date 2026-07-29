# =============================================================================
# RULES_BACKEND.PY - ADVANCED ANOMALY DETECTION & PATTERN MINING ENGINE
# =============================================================================

import re
import logging
import pandas as pd
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules
from mlxtend.preprocessing import TransactionEncoder

# Setup logging for production traceability
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

COLUMN_MAP = {
    r'student[_\s]*id': 'StudentID',
    r'attendance[_\s]*\(?(\d+)\)?': 'Attendance{}',
    r'course[_\s]*work[_\s]*\(?(\d+)\)?%?': 'Coursework{}',
    r'exam[_\s]*\(?(\d+)\)?': 'Exam{}',
    r'final[_\s]*grade[_\s]*\(?\d*\)?%?': 'FinalGrade',
    r'gpa': 'GPA',
    r'absences?': 'Absences',
    r'department': 'Department',
    r'major': 'Department',
    r'course': 'Department',
    r'tutor': 'Tutoring',
    r'parental[_\s]*support': 'ParentalSupport',
    r'extra[_\s]*curricular': 'Extracurricular'
}

TIER_RANGES = {
    'Attendance': {'Low': '0-60%', 'Medium': '61-80%', 'High': '81-90%', 'Excellent': '91-100%'},
    'Coursework': {'D': '0-50%', 'C': '51-70%', 'B': '71-90%', 'A': '91-100%'},
    'Exam': {'F': '0-50%', 'C': '51-70%', 'B': '71-90%', 'A': '91-100%'},
    'GPA': {'F': '<1.0', 'D': '1.0-1.9', 'C': '2.0-2.9', 'B': '3.0-3.6', 'A': '3.7-4.0'},
    'Absences': {'Low': '0-5', 'Moderate': '6-10', 'High': '11-20', 'VeryHigh': '21+'}
}

def get_tier_legend():
    return TIER_RANGES

def format_item_with_range(item_str):
    if '=' not in item_str: return item_str
    parts = item_str.split('=')
    if len(parts) != 2: return item_str
    attr, value = parts
    attr_clean = attr.replace('_Tier', '').replace('(%)', '').replace('_', ' ').strip()
    
    for category, ranges in TIER_RANGES.items():
        if category.lower() in attr_clean.lower() and value in ranges:
            return f"{attr_clean}={value} ({ranges[value]})"
    return f"{attr_clean}={value}"

def normalize_columns(df):
    df = df.copy()
    new_cols = {}
    for col in df.columns:
        lower = col.strip().lower()
        for pattern, canon in COLUMN_MAP.items():
            m = re.match(pattern, lower)
            if m:
                new_cols[col] = canon.format(m.group(1)) if '{}' in canon and m.groups() else canon
                break
    return df.rename(columns=new_cols)

def get_departments(df):
    dept_col = next((c for c in df.columns if c.lower().strip() in ['department', 'major', 'course']), None)
    return sorted([str(d).strip() for d in df[dept_col].dropna().unique()]) if dept_col else []

def filter_by_departments(df, selected_departments):
    if not selected_departments or 'All' in selected_departments: return df
    dept_col = next((c for c in df.columns if c.lower().strip() in ['department', 'major', 'course']), None)
    return df[df[dept_col].astype(str).str.strip().isin(selected_departments)].copy() if dept_col else df

def preprocess_multidimensional_data(df):
    df = df.copy().reset_index(drop=True)
    df = normalize_columns(df)
    if 'StudentID' not in df.columns: raise ValueError("Dataset must contain a valid Student Identifier.")
    
    student_ids = df['StudentID'].astype(str)
    
    for col in df.columns:
        if 'attendance' in col.lower():
            df[f'{col}_Tier'] = pd.cut(pd.to_numeric(df[col], errors='coerce'), bins=[-1,60,80,90,100], labels=['Low','Medium','High','Excellent'])
        elif 'coursework' in col.lower() or 'assignment' in col.lower():
            df[f'{col}_Tier'] = pd.cut(pd.to_numeric(df[col], errors='coerce'), bins=[-1,50,70,90,100], labels=['D','C','B','A'])
        elif 'exam' in col.lower() or 'midterm' in col.lower() or 'final_score' in col.lower():
            df[f'{col}_Tier'] = pd.cut(pd.to_numeric(df[col], errors='coerce'), bins=[-1,50,70,90,100], labels=['F','C','B','A'])
            
    if 'GPA' in df.columns:
        df['GPA_Tier'] = pd.cut(pd.to_numeric(df['GPA'], errors='coerce'), bins=[-1,1,2,3,3.6,4], labels=['F','D','C','B','A'])
    if 'Absences' in df.columns:
        df['Absences_Tier'] = pd.cut(pd.to_numeric(df['Absences'], errors='coerce'), bins=[-1,5,10,20,999], labels=['Low','Moderate','High','VeryHigh'])
        
    for col in ['Tutoring','ParentalSupport','Extracurricular','Sports','Music','Volunteering','Extracurricular_Activities','Internet_Access_at_Home']:
        if col in df.columns:
            df[col] = df[col].astype(str).str.lower().map({'1':'Yes','0':'No','yes':'Yes','no':'No','true':'Yes','false':'No'}).fillna('No')
            
    return df, student_ids

def create_transaction_dataset(df, student_ids):
    transactions, student_map = [], {}
    for idx, row in df.iterrows():
        txn = [f"{col}={row[col]}" for col in df.columns if col.endswith('_Tier') or col in ['Tutoring','ParentalSupport','Extracurricular'] if pd.notna(row[col]) and row[col] != 'Missing']
        transactions.append(txn)
        student_map[idx] = student_ids.iloc[idx]
    return transactions, student_map

def generate_multidimensional_rules(transactions, min_support=0.15, min_confidence=0.6, use_algorithm="FP-Growth"):
    te = TransactionEncoder()
    te_ary = te.fit(transactions).transform(transactions)
    df_enc = pd.DataFrame(te_ary, columns=te.columns_)
    
    # VISA UPGRADE: Modular Scalable Algorithm Switching
    if use_algorithm == "FP-Growth" or len(transactions) > 2500:
        logging.info(f"Executing FP-Growth execution array for {len(transactions)} rows.")
        freq = fpgrowth(df_enc, min_support=min_support, use_colnames=True)
    else:
        logging.info("Executing standard Apriori matrix scan.")
        freq = apriori(df_enc, min_support=min_support, use_colnames=True)
        
    if freq.empty: return pd.DataFrame(), df_enc
    
    rules = association_rules(freq, metric="confidence", min_threshold=min_confidence)
    rules['antecedents'] = rules['antecedents'].apply(lambda s: ', '.join(s))
    rules['consequents'] = rules['consequents'].apply(lambda s: ', '.join(s))
    return rules, df_enc

# =============================================================================
# NEW FEATURE: ANOMALY ENGINE (PROFESSOR FEEDBACK)
# =============================================================================
def analyze_student_outliers(rules_df, transactions, student_map, raw_df):
    """
    Identifies students who evade institutional rule patterns.
    1. Uncovered Students: 0 rules apply to them.
    2. Exception Students: Match IF statement but break the expected outcome.
    """
    if rules_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    all_students = set(student_map.values())
    covered_students = set()
    exception_records = []

    for _, row in rules_df.iterrows():
        ant = set(row['antecedents'].split(', '))
        cons = set(row['consequents'].split(', '))
        
        for idx, txn in enumerate(transactions):
            student_id = student_map[idx]
            txn_set = set(txn)
            
            if ant.issubset(txn_set):
                if cons.issubset(txn_set):
                    covered_students.add(student_id)
                else:
                    # Student matches behavioral conditions but breaks prediction!
                    exception_records.append({
                        'StudentID': student_id,
                        'Broken_Rule': row['Readable_Explanation'],
                        'Actual_Behavior': ", ".join(list(txn_set - ant))
                    })

    uncovered_ids = list(all_students - covered_students)
    uncovered_df = raw_df[raw_df['StudentID'].astype(str).isin(uncovered_ids)].copy()
    exceptions_df = pd.DataFrame(exception_records).drop_duplicates(subset=['StudentID', 'Broken_Rule'])
    
    return uncovered_df, exceptions_df

def generate_enhancements(rules, transactions, student_map):
    if rules.empty: return rules
    expl, rl, recs, nums, mids = [], [], [], [], []
    
    def explain(a, c):
        ant_text = ' and '.join([format_item_with_range(i).replace('=', ': ') for i in a.split(',')])
        cons_text = ' and '.join([format_item_with_range(i).replace('=', ': ') for i in c.split(',')])
        return f"If student profile exhibits [{ant_text}], they systematically align with [{cons_text}]."
    
    for _, row in rules.iterrows():
        a, c = row['antecedents'], row['consequents']
        expl.append(explain(a, c))
        risk = "At Risk" if any(x in c for x in ['F', 'D', 'VeryHigh']) else "Excellent" if any(x in c for x in ['A', 'B', 'Excellent']) else "Stable"
        rl.append(risk)
        recs.append("Trigger Targeted Intervention Group" if risk == "At Risk" else "Track Progression Pattern")
        
        ant = set(a.split(', '))
        matched = [student_map[i] for i, txn in enumerate(transactions) if ant.issubset(set(txn))]
        nums.append(len(matched))
        mids.append(matched)
        
    rules['Readable_Explanation'] = expl
    rules['Risk_Level'] = rl
    rules['Recommendation'] = recs
    rules['Num_Matching_Students'] = nums
    rules['Matching_Student_IDs'] = mids
    return rules

def get_limitations():
    return [
        "In-memory processing bottleneck optimized using transient FP-tree architecture.",
        "Discretization boundaries utilize static standard scholastic partitions.",
        "Privacy constraints dictate explicit token handling of StudentIDs."
    ]
























# # =============================================================================
# # RULES_BACKEND.PY - STUDENT PERFORMANCE ASSOCIATION RULE MINING BACKEND
# # =============================================================================
# # PURPOSE: Core processing engine for association rule mining on student data
# # AUTHOR: David King
# # UNIVERSITY: University of Buckingham
# # =============================================================================

# # -----------------------------------------------------------------------------
# # IMPORTS - External libraries required for functionality
# # -----------------------------------------------------------------------------
# import re  # Regular expressions - for flexible text pattern matching in column names
# import pandas as pd  # Data manipulation and analysis library
# from mlxtend.frequent_patterns import apriori, association_rules  # Apriori algorithm implementation
# from mlxtend.preprocessing import TransactionEncoder  # Converts data to transaction format for Apriori

# # WHY THESE IMPORTS?
# # - re: Allows flexible column name matching (e.g., "Attendance", "Attendance (%)", "Attendance1" all map to same concept)
# # - pandas: Industry-standard for data manipulation; handles CSV reading, binning, grouping
# # - mlxtend: Provides battle-tested Apriori implementation; saves us from coding algorithm from scratch
# # - TransactionEncoder: Converts our DataFrame into the binary transaction format Apriori requires


# # =============================================================================
# # SECTION 1: COLUMN MAPPING CONFIGURATION
# # =============================================================================
# # PURPOSE: Define flexible patterns to recognize different column name variations
# # JUSTIFICATION: Different institutions use different naming conventions
# #                (e.g., "Department" vs "Major" vs "Course")
# # =============================================================================

# COLUMN_MAP = {
#     # Pattern (regex) : Standardized Name
#     # WHY REGEX? Allows matching variations like "Student ID", "StudentID", "student_id"
    
#     r'student[_\s]*id': 'StudentID',
#     # Matches: student_id, Student ID, studentid, etc.
    
#     r'attendance[_\s]*\(?(\d+)\)?': 'Attendance{}',
#     # Matches: Attendance, Attendance1, Attendance (1), attendance_2
#     # The {} placeholder gets filled with the number if present
    
#     r'course[_\s]*work[_\s]*\(?(\d+)\)?%?': 'Coursework{}',
#     # Matches: Coursework, Course work(1)%, coursework_2, etc.
    
#     r'exam[_\s]*\(?(\d+)\)?': 'Exam{}',
#     # Matches: Exam, Exam1, Exam (2), etc.
    
#     r'final[_\s]*grade[_\s]*\(?\d*\)?%?': 'FinalGrade',
#     # Matches: Final Grade, FinalGrade, Final_Grade (%), etc.
    
#     r'gpa': 'GPA',
#     # Simple match for GPA column
    
#     r'absences?': 'Absences',
#     # Matches both "Absence" and "Absences"
    
#     r'tutor': 'Tutoring',
#     r'parental[_\s]*support': 'ParentalSupport',
#     r'extra[_\s]*curricular': 'Extracurricular',
#     r'sports?': 'Sports',
#     r'music': 'Music',
#     r'volunteer': 'Volunteering',
    
#     # DEPARTMENT MAPPING - Critical for department filtering feature
#     r'department': 'Department',
#     r'major': 'Department',  # Some institutions use "Major" instead
#     r'course': 'Department'  # Or "Course"
# }

# # WHAT IF REMOVED? System would fail on any dataset with non-standard column names
# # IMPACT: High - Would require exact column name matches, breaking flexibility


# # =============================================================================
# # SECTION 2: TIER RANGES DICTIONARY
# # =============================================================================
# # PURPOSE: Define the human-readable ranges for each category
# # JUSTIFICATION: Enables the "readable ranges" innovation (Attendance: Low (0-60%))
# # =============================================================================

# TIER_RANGES = {
#     # Each category maps tier labels to their percentage/score ranges
    
#     'Attendance': {
#         'Low': '0-60%',        # Students attending 0-60% of classes
#         'Medium': '61-80%',    # Students attending 61-80% of classes
#         'High': '81-90%',      # Students attending 81-90% of classes
#         'Excellent': '91-100%' # Students attending 91-100% of classes
#     },
    
#     'Coursework': {
#         'D': '0-50%',   # Failing/poor coursework
#         'C': '51-70%',  # Average coursework
#         'B': '71-90%',  # Good coursework
#         'A': '91-100%'  # Excellent coursework
#     },
    
#     'Assignments': {  # Alternative name for coursework
#         'D': '0-50%',
#         'C': '51-70%',
#         'B': '71-90%',
#         'A': '91-100%'
#     },
    
#     'Exam': {
#         'F': '0-50%',   # Fail
#         'C': '51-70%',  # Pass
#         'B': '71-90%',  # Good
#         'A': '91-100%'  # Excellent
#     },
    
#     'Midterm': {  # Same as Exam
#         'F': '0-50%',
#         'C': '51-70%',
#         'B': '71-90%',
#         'A': '91-100%'
#     },
    
#     'Final_Score': {  # Same as Exam
#         'F': '0-50%',
#         'C': '51-70%',
#         'B': '71-90%',
#         'A': '91-100%'
#     },
    
#     'Grade': {  # Standard letter grades
#         'F': '0-50%',
#         'D': '51-60%',  # Note: D added here for standard grading
#         'C': '61-70%',
#         'B': '71-90%',
#         'A': '91-100%'
#     },
    
#     'GPA': {  # Grade Point Average on 4.0 scale
#         'F': '<1.0',      # Failing GPA
#         'D': '1.0-1.9',   # Poor GPA
#         'C': '2.0-2.9',   # Average GPA
#         'B': '3.0-3.6',   # Good GPA
#         'A': '3.7-4.0'    # Excellent GPA
#     },
    
#     'Absences': {
#         'Low': '0-5',         # Few absences (good)
#         'Moderate': '6-10',   # Some absences (concerning)
#         'High': '11-20',      # Many absences (at risk)
#         'VeryHigh': '21+'     # Excessive absences (critical)
#     }
# }

# # WHY THIS STRUCTURE? Allows easy lookup: TIER_RANGES['Attendance']['Low'] = '0-60%'
# # WHAT IF REMOVED? Rules would show cryptic labels like "Low" with no explanation
# # IMPACT: High - Loses the "readable ranges" innovation that makes system user-friendly


# # =============================================================================
# # FUNCTION: get_tier_legend()
# # =============================================================================
# def get_tier_legend():
#     """
#     PURPOSE: Return the complete tier ranges dictionary for display in UI
    
#     RETURNS:
#         dict: Complete TIER_RANGES dictionary
    
#     JUSTIFICATION: Provides reference legend in sidebar for educators
    
#     USAGE: Called by web app to populate the collapsible tier legend
#     """
#     return TIER_RANGES

# # WHAT IF REMOVED? Legend wouldn't display in web app sidebar
# # IMPACT: Medium - Users could still see ranges in rules, but no quick reference


# # =============================================================================
# # FUNCTION: format_item_with_range()
# # =============================================================================
# def format_item_with_range(item_str):
#     """
#     PURPOSE: Convert cryptic tier labels to human-readable format with ranges
    
#     EXAMPLE:
#         Input:  "Attendance (%)_Tier=Low"
#         Output: "Attendance=Low (0-60%)"
    
#     PARAMETERS:
#         item_str (str): Original item from Apriori rule (e.g., "Attendance (%)_Tier=Low")
    
#     RETURNS:
#         str: Formatted string with range (e.g., "Attendance=Low (0-60%)")
    
#     JUSTIFICATION: This is the CORE of the "readable ranges" innovation
#                    Transforms technical output into educator-friendly text
    
#     ALGORITHM:
#         1. Split item by '=' to get attribute and value
#         2. Clean up attribute name (remove _Tier, %, underscores)
#         3. Look up matching range in TIER_RANGES dictionary
#         4. Append range in parentheses
#         5. Handle Yes/No values (no range needed)
#     """
#     # STEP 1: Check if item has '=' separator
#     if '=' not in item_str:
#         return item_str  # Return unchanged if no '=' found
    
#     # STEP 2: Split into attribute and value
#     parts = item_str.split('=')
#     if len(parts) != 2:
#         return item_str  # Invalid format, return unchanged
    
#     attr, value = parts
    
#     # STEP 3: Clean up attribute name
#     # Remove "_Tier" suffix, "()" characters, replace underscores with spaces
#     attr_clean = attr.replace('_Tier', '').replace('(%)', '').replace('_', ' ').strip()
    
#     # STEP 4: Find matching range in TIER_RANGES
#     for category, ranges in TIER_RANGES.items():
#         # Check if category name appears in the attribute (case-insensitive)
#         if category.lower() in attr_clean.lower():
#             # Check if value exists in this category's ranges
#             if value in ranges:
#                 # Return formatted string with range
#                 return f"{attr_clean}={value} ({ranges[value]})"
    
#     # STEP 5: Handle Yes/No values (categorical, no range needed)
#     if value in ['Yes', 'No']:
#         return f"{attr_clean}={value}"
    
#     # If no match found, return original
#     return item_str

# # WHAT IF REMOVED? Rules would show "Attendance (%)_Tier=Low" instead of "Attendance: Low (0-60%)"
# # IMPACT: CRITICAL - Loses main usability innovation; rules become cryptic


# # =============================================================================
# # FUNCTION: normalize_columns()
# # =============================================================================
# def normalize_columns(df):
#     """
#     PURPOSE: Standardize column names across different CSV formats
    
#     WHY NEEDED? Different institutions use different naming:
#         - "Student ID" vs "StudentID" vs "student_id"
#         - "Attendance" vs "Attendance (%)" vs "Attendance1"
    
#     PARAMETERS:
#         df (DataFrame): Input dataframe with potentially non-standard column names
    
#     RETURNS:
#         DataFrame: Same data but with standardized column names
    
#     ALGORITHM:
#         1. Create copy of dataframe (don't modify original)
#         2. For each column in the dataframe:
#             a. Convert to lowercase and strip whitespace
#             b. Try to match against each pattern in COLUMN_MAP
#             c. If match found, add to rename mapping
#         3. Rename all matched columns at once
#         4. Return dataframe with standardized names
    
#     JUSTIFICATION: Enables system to work with ANY CSV format automatically
#                    Without this, users would need to manually rename columns
#     """
#     df = df.copy()  # Create copy to avoid modifying original
#     new_cols = {}   # Dictionary to store old_name: new_name mappings
    
#     # Loop through each column in the dataframe
#     for col in df.columns:
#         lower = col.strip().lower()  # Normalize to lowercase, remove spaces
#         mapped = None  # Will store the standardized name
        
#         # Try to match column against each pattern in COLUMN_MAP
#         for pattern, canon in COLUMN_MAP.items():
#             m = re.match(pattern, lower)  # Attempt regex match
            
#             if m:  # If pattern matched
#                 # Check if canonical name has {} placeholder for numbers
#                 if '{}' in canon and m.groups():
#                     # Fill placeholder with captured number
#                     mapped = canon.format(m.group(1))
#                 else:
#                     # Use canonical name as-is
#                     mapped = canon
#                 break  # Stop checking other patterns
        
#         # If a mapping was found, add to rename dictionary
#         if mapped:
#             new_cols[col] = mapped
    
#     # Rename all columns at once and return
#     return df.rename(columns=new_cols)

# # WHAT IF REMOVED? System would fail on any CSV with non-exact column names
# # IMPACT: CRITICAL - Would break on most real-world datasets


# # =============================================================================
# # FUNCTION: get_departments()
# # =============================================================================
# def get_departments(df):
#     """
#     PURPOSE: Extract list of unique departments from uploaded dataset
    
#     WHY NEEDED? Powers the department filter dropdown in web interface
    
#     PARAMETERS:
#         df (DataFrame): Raw uploaded dataframe
    
#     RETURNS:
#         list: Sorted list of unique department names (as strings)
    
#     ALGORITHM:
#         1. Search for department column (before normalization to preserve original names)
#         2. Extract unique values
#         3. Remove any null/NaN values
#         4. Convert to strings and strip whitespace
#         5. Sort alphabetically
#         6. Return list
    
#     JUSTIFICATION: Enables department-specific analysis feature
#                    Automatic detection means no manual configuration needed
#     """
#     # Find department column by checking common variants
#     dept_col = None
#     for col in df.columns:
#         # Check if column name matches department/major/course (case-insensitive)
#         if col.lower().strip() in ['department', 'major', 'course']:
#             dept_col = col
#             break  # Stop at first match
    
#     # If department column found
#     if dept_col:
#         # Get unique values, remove nulls, convert to strings, strip whitespace
#         departments = df[dept_col].dropna().unique().tolist()
#         return sorted([str(d).strip() for d in departments])
    
#     # If no department column found, return empty list
#     return []

# # WHAT IF REMOVED? Department filter wouldn't work; web app would show no departments
# # IMPACT: HIGH - Loses department filtering feature (key innovation)


# # =============================================================================
# # FUNCTION: filter_by_departments()
# # =============================================================================
# def filter_by_departments(df, selected_departments):
#     """
#     PURPOSE: Filter dataframe to include only students from selected departments
    
#     WHY NEEDED? Enables targeted analysis (e.g., only Computer Science students)
    
#     PARAMETERS:
#         df (DataFrame): Full student dataframe
#         selected_departments (list): List of department names to keep (e.g., ['CS', 'Engineering'])
    
#     RETURNS:
#         DataFrame: Filtered dataframe containing only selected departments
#                    OR original dataframe if 'All' selected or no departments specified
    
#     ALGORITHM:
#         1. Check if filtering needed ('All' means no filtering)
#         2. Find department column in dataframe
#         3. Filter rows where department matches selection
#         4. Return filtered dataframe
    
#     JUSTIFICATION: Core feature for department-specific rule generation
#                    Allows educators to see patterns specific to their department
#     """
#     # CASE 1: No filtering needed
#     if not selected_departments or selected_departments == ['All'] or 'All' in selected_departments:
#         return df  # Return full dataframe
    
#     # CASE 2: Filtering needed - find department column
#     dept_col = None
#     for col in df.columns:
#         if col.lower().strip() in ['department', 'major', 'course']:
#             dept_col = col
#             break
    
#     # If department column found
#     if dept_col:
#         # Filter: keep only rows where department is in selected list
#         # Use .isin() for matching, convert to string and strip for robustness
#         filtered = df[df[dept_col].astype(str).str.strip().isin(selected_departments)].copy()
        
#         # Warn if filtering resulted in empty dataset
#         if filtered.empty:
#             print(f"Warning: No students found for departments {selected_departments}")
        
#         return filtered
    
#     # If no department column found, return unfiltered
#     print("Warning: No department column found in dataset")
#     return df

# # WHAT IF REMOVED? All analyses would include all departments mixed together
# # IMPACT: HIGH - Loses ability to analyze departments separately (key feature)


# # =============================================================================
# # FUNCTION: preprocess_multidimensional_data()
# # =============================================================================
# def preprocess_multidimensional_data(df):
#     """
#     PURPOSE: Transform raw CSV data into categorical tiers suitable for Apriori
    
#     WHY NEEDED? Apriori requires categorical data, but we have continuous scores
#                 Example: Convert attendance "85%" into tier "High (81-90%)"
    
#     PARAMETERS:
#         df (DataFrame): Normalized dataframe with standard column names
    
#     RETURNS:
#         tuple: (processed_df, student_ids)
#             - processed_df: DataFrame with new "_Tier" columns for each attribute
#             - student_ids: Series of student IDs (needed for tracking which students match rules)
    
#     ALGORITHM:
#         1. Normalize columns (if not already done)
#         2. Extract and store student IDs
#         3. BINNING LOOP: For each performance attribute (attendance, coursework, exams):
#             a. Use pd.cut() to bin continuous values into categories
#             b. Create new column with "_Tier" suffix
#         4. Handle special columns (GPA, Absences, categorical fields)
#         5. Return processed dataframe and student IDs
    
#     JUSTIFICATION: Core data transformation step
#                    pd.cut() is industry-standard for binning
#                    Bins chosen based on educational research and institutional norms
#     """
#     df = df.copy().reset_index(drop=True)  # Fresh copy with reset index
    
#     # Normalize columns if not already done
#     if 'StudentID' not in df.columns:
#         df = normalize_columns(df)
    
#     # Validate that StudentID exists (critical requirement)
#     if 'StudentID' not in df.columns:
#         raise ValueError("Missing StudentID column")
    
#     # Extract student IDs as strings (needed later for matching)
#     student_ids = df['StudentID'].astype(str)
    
#     # -------------------------------------------------------------------------
#     # BINNING SECTION 1: FLEXIBLE COLUMN DETECTION
#     # -------------------------------------------------------------------------
#     # WHY? Datasets may have "Attendance", "Attendance1", "Attendance (%)", etc.
#     # SOLUTION: Search for any column containing keywords
    
#     attendance_cols = [col for col in df.columns if 'attendance' in col.lower()]
#     coursework_cols = [col for col in df.columns if 'coursework' in col.lower() or 'assignment' in col.lower()]
#     exam_cols = [col for col in df.columns if 'exam' in col.lower() or 'midterm' in col.lower()]
    
#     # -------------------------------------------------------------------------
#     # BINNING SECTION 2: PROCESS ATTENDANCE COLUMNS
#     # -------------------------------------------------------------------------
#     for a_col in attendance_cols:
#         if a_col in df.columns:
#             # Use pandas cut() to bin continuous values into categories
#             # bins=[-1,60,80,90,100] creates ranges: (-1,60], (60,80], (80,90], (90,100]
#             # labels assign names to each range
#             df[f'{a_col}_Tier'] = pd.cut(
#                 pd.to_numeric(df[a_col], errors='coerce'),  # Convert to numeric, NaN if fails
#                 bins=[-1, 60, 80, 90, 100],  # Bin edges
#                 labels=['Low', 'Medium', 'High', 'Excellent']  # Bin labels
#             )
#             # Result: New column "Attendance_Tier" with values Low/Medium/High/Excellent
    
#     # WHY THESE BINS? Based on educational research:
#     # - Below 60%: At-risk students (poor attendance)
#     # - 60-80%: Average students
#     # - 80-90%: Good students
#     # - Above 90%: Excellent students
    
#     # -------------------------------------------------------------------------
#     # BINNING SECTION 3: PROCESS COURSEWORK/ASSIGNMENT COLUMNS
#     # -------------------------------------------------------------------------
#     for cw_col in coursework_cols:
#         if cw_col in df.columns:
#             df[f'{cw_col}_Tier'] = pd.cut(
#                 pd.to_numeric(df[cw_col], errors='coerce'),
#                 bins=[-1, 50, 70, 90, 100],  # Different bins for grading
#                 labels=['D', 'C', 'B', 'A']  # Standard letter grades
#             )
    
#     # WHY THESE BINS? Standard grading scale:
#     # - Below 50%: Fail/D
#     # - 50-70%: C (average)
#     # - 70-90%: B (good)
#     # - Above 90%: A (excellent)
    
#     # -------------------------------------------------------------------------
#     # BINNING SECTION 4: PROCESS EXAM COLUMNS
#     # -------------------------------------------------------------------------
#     for ex_col in exam_cols:
#         if ex_col in df.columns:
#             df[f'{ex_col}_Tier'] = pd.cut(
#                 pd.to_numeric(df[ex_col], errors='coerce'),
#                 bins=[-1, 50, 70, 90, 100],
#                 labels=['F', 'C', 'B', 'A']  # F for fail instead of D
#             )
    
#     # -------------------------------------------------------------------------
#     # SPECIAL HANDLING: FINAL SCORE
#     # -------------------------------------------------------------------------
#     if 'Final_Score' in df.columns:
#         df['Final_Score_Tier'] = pd.cut(
#             pd.to_numeric(df['Final_Score'], errors='coerce'),
#             bins=[-1, 50, 70, 90, 100],
#             labels=['F', 'C', 'B', 'A']
#         )
    
#     # -------------------------------------------------------------------------
#     # SPECIAL HANDLING: FINAL GRADE (if already letter grades)
#     # -------------------------------------------------------------------------
#     if 'FinalGrade' in df.columns:
#         # Map to standard A/B/C/D/F, handle invalid values as 'Missing'
#         df['FinalGrade_Tier'] = df['FinalGrade'].astype(str).str.upper().map(
#             lambda x: x if x in ['A', 'B', 'C', 'D', 'F'] else 'Missing'
#         )
    
#     # -------------------------------------------------------------------------
#     # SPECIAL HANDLING: GRADE (your dataset has this)
#     # -------------------------------------------------------------------------
#     if 'Grade' in df.columns:
#         df['Grade_Tier'] = df['Grade'].astype(str).str.upper().map(
#             lambda x: x if x in ['A', 'B', 'C', 'D', 'F'] else 'Missing'
#         )
    
#     # -------------------------------------------------------------------------
#     # SPECIAL HANDLING: GPA (4.0 scale)
#     # -------------------------------------------------------------------------
#     if 'GPA' in df.columns:
#         def map_gpa(g):
#             """Map GPA to letter grade equivalent"""
#             try:
#                 g = float(g)
#                 if g >= 3.7: return 'A'   # 3.7-4.0 = A
#                 if g >= 3.0: return 'B'   # 3.0-3.6 = B
#                 if g >= 2.0: return 'C'   # 2.0-2.9 = C
#                 if g >= 1.0: return 'D'   # 1.0-1.9 = D
#                 return 'F'                 # <1.0 = F
#             except:
#                 return 'Missing'           # Handle non-numeric
        
#         df['GPA_Tier'] = df['GPA'].apply(map_gpa)
    
#     # -------------------------------------------------------------------------
#     # SPECIAL HANDLING: ABSENCES
#     # -------------------------------------------------------------------------
#     if 'Absences' in df.columns:
#         df['Absences_Tier'] = pd.cut(
#             pd.to_numeric(df['Absences'], errors='coerce'),
#             bins=[-1, 5, 10, 20, 999],  # 999 captures any high value
#             labels=['Low', 'Moderate', 'High', 'VeryHigh']
#         )
    
#     # WHY THESE BINS? Absence thresholds:
#     # - 0-5: Normal (Low concern)
#     # - 6-10: Moderate concern
#     # - 11-20: High concern (at-risk)
#     # - 21+: Critical (very high risk)
    
#     # -------------------------------------------------------------------------
#     # CATEGORICAL FIELDS: Convert to Yes/No
#     # -------------------------------------------------------------------------
#     categorical_fields = [
#         'Tutoring', 'ParentalSupport', 'Extracurricular', 'Sports', 
#         'Music', 'Volunteering', 'Extracurricular_Activities', 
#         'Internet_Access_at_Home'
#     ]
    
#     for col in categorical_fields:
#         if col in df.columns:
#             # Map various representations to standardized Yes/No
#             df[col] = df[col].astype(str).str.lower().map({
#                 '1': 'Yes',
#                 '0': 'No',
#                 'yes': 'Yes',
#                 'no': 'No',
#                 'true': 'Yes',
#                 'false': 'No'
#             }).fillna('No')  # Default to 'No' if missing
    
#     return df, student_ids

# # WHAT IF REMOVED? System would fail completely - Apriori can't process raw numbers
# # IMPACT: CRITICAL - This is the core data transformation step


# # =============================================================================
# # FUNCTION: create_transaction_dataset()
# # =============================================================================
# def create_transaction_dataset(df, student_ids):
#     """
#     PURPOSE: Convert preprocessed dataframe into transaction format for Apriori
    
#     TRANSACTION FORMAT EXAMPLE:
#         Student 1: ["Attendance_Tier=High", "Grade_Tier=A", "Tutoring=Yes"]
#         Student 2: ["Attendance_Tier=Low", "Grade_Tier=F", "Tutoring=No"]
    
#     WHY NEEDED? Apriori algorithm requires data in "market basket" format
#                 Each row (student) becomes a "basket" of items (attributes)
    
#     PARAMETERS:
#         df (DataFrame): Preprocessed dataframe with _Tier columns
#         student_ids (Series): Student ID series for tracking
    
#     RETURNS:
#         tuple: (transactions, student_map)
#             - transactions: List of lists, each inner list is one student's attributes
#             - student_map: Dictionary mapping transaction index to student ID
    
#     ALGORITHM:
#         1. Initialize empty lists for transactions and mapping
#         2. For each student (row) in dataframe:
#             a. Create empty transaction list
#             b. Loop through all columns
#             c. If column is a tier or categorical:
#                 - Extract value
#                 - Format as "Column=Value" string
#                 - Add to transaction
#             d. Append transaction to list
#             e. Store student ID mapping
#         3. Return transactions and mapping
    
#     JUSTIFICATION: Standard preprocessing for association rule mining
#                    "Column=Value" format makes rules interpretable
#     """
#     transactions = []  # Will store list of transactions
#     student_map = {}   # Will map index to student ID
    
#     # Loop through each row (student) in the dataframe
#     for idx, row in df.iterrows():
#         txn = []  # Transaction for this student
        
#         # Loop through all columns to find relevant attributes
#         for col in df.columns:
#             # Check if this is a tier column or categorical field
#             if col.endswith('_Tier') or col in [
#                 'Tutoring', 'ParentalSupport', 'Extracurricular', 
#                 'Sports', 'Music', 'Volunteering'
#             ]:
#                 val = row[col]  # Get value for this student
                
#                 # Only add if value exists and is not 'Missing'
#                 if pd.notna(val) and val != 'Missing':
#                     # Format as "ColumnName=Value"
#                     txn.append(f"{col}={val}")
        
#         # Add this student's transaction to the list
#         transactions.append(txn)
        
#         # Store mapping: transaction index -> student ID
#         student_map[idx] = student_ids.iloc[idx]
    
#     return transactions, student_map

# # EXAMPLE OUTPUT:
# # transactions = [
# #     ["Attendance (%)_Tier=High", "Grade_Tier=A", "Tutoring=Yes"],
# #     ["Attendance (%)_Tier=Low", "Grade_Tier=F", "Tutoring=No"],
# #     ...
# # ]
# # student_map = {0: "S001", 1: "S002", ...}

# # WHAT IF REMOVED? Apriori algorithm wouldn't have data in correct format
# # IMPACT: CRITICAL - Apriori would fail to run


# # =============================================================================
# # FUNCTION: generate_multidimensional_rules()
# # =============================================================================
# def generate_multidimensional_rules(transactions, min_support=0.15, min_confidence=0.6):
#     """
#     PURPOSE: Execute Apriori algorithm to discover association rules
    
#     APRIORI ALGORITHM: Finds frequent patterns in transactional data
#         Example rule: IF {Attendance=Low, Coursework=D} THEN {Grade=F}
    
#     PARAMETERS:
#         transactions (list): List of transaction lists from create_transaction_dataset()
#         min_support (float): Minimum frequency threshold (0.0 to 1.0)
#             Example: 0.15 = pattern must appear in at least 15% of students
#         min_confidence (float): Minimum reliability threshold (0.0 to 1.0)
#             Example: 0.6 = rule must be correct at least 60% of the time
    
#     RETURNS:
#         tuple: (rules_dataframe, encoded_dataframe)
#             - rules_dataframe: DataFrame containing discovered rules with metrics
#             - encoded_dataframe: Binary encoded transactions (for debugging)
    
#     ALGORITHM:
#         1. Encode transactions into binary format (TransactionEncoder)
#         2. Run Apriori to find frequent itemsets
#         3. Generate association rules from frequent itemsets
#         4. Convert frozensets to readable strings
#         5. Return rules dataframe
    
#     JUSTIFICATION:
#         - mlxtend.apriori: Industry-standard implementation, well-tested
#         - min_support: Filters out rare patterns (noise)
#         - min_confidence: Ensures rules are reliable
    
#     METRICS CALCULATED:
#         - Support: How often the pattern occurs (frequency)
#         - Confidence: How reliable the rule is (accuracy)
#         - Lift: Strength of association vs random chance
#     """
#     # STEP 1: ENCODE TRANSACTIONS
#     # TransactionEncoder converts list of lists into binary DataFrame
#     # Example: ["A", "B"] becomes [1, 1, 0, 0, ...] where 1=present, 0=absent
#     te = TransactionEncoder()
#     te_ary = te.fit(transactions).transform(transactions)
#     df_enc = pd.DataFrame(te_ary, columns=te.columns_)
    
#     # WHY BINARY? Apriori algorithm requires binary (True/False) representation
#     # Each column becomes one possible item (e.g., "Attendance_Tier=Low")
#     # Each row (student) has True/False for each item
    
#     # STEP 2: RUN APRIORI ALGORITHM
#     # Finds all frequent itemsets (patterns) that meet min_support threshold
#     freq = apriori(df_enc, min_support=min_support, use_colnames=True)
    
#     # WHY min_support? Filters out rare patterns that might be noise
#     # Example: If min_support=0.15, pattern must appear in >=15% of students
#     # APRIORI PRINCIPLE: If itemset {A,B,C} is frequent, then {A,B} must also be frequent
#     # This allows pruning of search space for efficiency
    
#     # STEP 3: GENERATE ASSOCIATION RULES
#     # Takes frequent itemsets and creates IF-THEN rules
#     rules = association_rules(freq, metric="confidence", min_threshold=min_confidence)
    
#     # WHY confidence metric? Measures how often rule is correct
#     # Example: IF {Low Attendance} THEN {Fail Grade} with 87% confidence
#     #          means 87% of students with low attendance failed
    
#     # METRICS IN RULES DATAFRAME:
#     # - antecedents: The IF part (conditions)
#     # - consequents: The THEN part (outcome)
#     # - support: Frequency of the full pattern
#     # - confidence: P(consequent|antecedent) - reliability
#     # - lift: confidence/P(consequent) - strength vs random
#     #         lift > 1: positive correlation
#     #         lift = 1: no correlation
#     #         lift < 1: negative correlation
    
#     # STEP 4: CONVERT FROZENSETS TO READABLE STRINGS
#     # mlxtend returns antecedents/consequents as frozensets (immutable sets)
#     # Convert to comma-separated strings for easier handling
#     rules['antecedents'] = rules['antecedents'].apply(lambda s: ', '.join(s))
#     rules['consequents'] = rules['consequents'].apply(lambda s: ', '.join(s))
    
#     # BEFORE: antecedents = frozenset({'Attendance_Tier=Low', 'Grade_Tier=F'})
#     # AFTER:  antecedents = 'Attendance_Tier=Low, Grade_Tier=F'
    
#     return rules, df_enc

# # WHAT IF REMOVED? No rules would be generated - system core would be missing
# # IMPACT: CRITICAL - This IS the association rule mining (the project's purpose)


# # =============================================================================
# # FUNCTION: generate_enhancements()
# # =============================================================================
# def generate_enhancements(rules, transactions, student_map):
#     """
#     PURPOSE: Enrich discovered rules with human-readable explanations and metadata
    
#     WHY NEEDED? Raw Apriori output is technical; educators need plain language
    
#     PARAMETERS:
#         rules (DataFrame): Rules from generate_multidimensional_rules()
#         transactions (list): Original transaction list
#         student_map (dict): Index to StudentID mapping
    
#     RETURNS:
#         DataFrame: Rules with additional columns:
#             - Readable_Explanation: Natural language description
#             - Risk_Level: At Risk / Stable / Excellent
#             - Recommendation: Actionable advice
#             - Num_Matching_Students: Count of students matching rule
#             - Matching_Student_IDs: List of specific student IDs
    
#     ALGORITHM:
#         1. Define helper functions (explain, risk, rec)
#         2. Loop through each rule
#         3. Generate explanation with ranges
#         4. Determine risk level from consequent
#         5. Generate recommendation based on risk
#         6. Find matching students
#         7. Add all as new columns
#         8. Return enriched dataframe
    
#     JUSTIFICATION: Transforms technical output into actionable insights
#                    Enables early intervention by identifying specific students
#     """
#     # Initialize lists to store enhancements for each rule
#     expl = []   # Explanations
#     rl = []     # Risk levels
#     recs = []   # Recommendations
#     nums = []   # Number of matching students
#     mids = []   # Matching student IDs
    
#     # -------------------------------------------------------------------------
#     # HELPER FUNCTION: explain()
#     # -------------------------------------------------------------------------
#     def explain(a, c):
#         """
#         Generate natural language explanation with ranges
        
#         PARAMETERS:
#             a (str): Antecedents (comma-separated)
#             c (str): Consequents (comma-separated)
        
#         RETURNS:
#             str: Human-readable explanation
        
#         EXAMPLE:
#             Input:  a = "Attendance (%)_Tier=Low, Coursework_Tier=D"
#                     c = "Grade_Tier=F"
#             Output: "If a student has Attendance: Low (0-60%) and Coursework: D (0-50%), 
#                      they likely have Grade: F (0-50%)."
#         """
#         # Split comma-separated items
#         ant_items = [item.strip() for item in a.split(',')]
#         cons_items = [item.strip() for item in c.split(',')]
        
#         # Format each antecedent with ranges
#         ant_formatted = []
#         for item in ant_items:
#             formatted = format_item_with_range(item)  # Apply range formatting
#             formatted = formatted.replace('=', ': ').replace('_', ' ')  # Make natural
#             ant_formatted.append(formatted)
        
#         # Format each consequent with ranges
#         cons_formatted = []
#         for item in cons_items:
#             formatted = format_item_with_range(item)
#             formatted = formatted.replace('=', ': ').replace('_', ' ')
#             cons_formatted.append(formatted)
        
#         # Join with 'and' for multiple items
#         ant_text = ' and '.join(ant_formatted)
#         cons_text = ' and '.join(cons_formatted)
        
#         # Create natural language sentence
#         return f"If a student has {ant_text}, they likely have {cons_text}."
    
#     # -------------------------------------------------------------------------
#     # HELPER FUNCTION: risk()
#     # -------------------------------------------------------------------------
#     def risk(c):
#         """
#         Determine risk level based on consequent
        
#         LOGIC:
#             - If consequent contains F, D, or VeryHigh → At Risk
#             - If consequent contains C, Moderate, or High → Stable
#             - If consequent contains A, B, Low, or Excellent → Excellent
#             - Otherwise → Unknown
        
#         PARAMETERS:
#             c (str): Consequent string
        
#         RETURNS:
#             str: Risk level (At Risk / Stable / Excellent / Unknown)
        
#         JUSTIFICATION: Enables automatic flagging of concerning patterns
#                        Helps prioritize which rules need immediate attention
#         """
#         if any(x in c for x in ['F', 'D', 'VeryHigh']):
#             return "At Risk"
#         if any(x in c for x in ['C', 'Moderate', 'High']):
#             return "Stable"
#         if any(x in c for x in ['B', 'A', 'Low', 'Excellent']):
#             return "Excellent"
#         return "Unknown"
    
#     # -------------------------------------------------------------------------
#     # HELPER FUNCTION: rec()
#     # -------------------------------------------------------------------------
#     def rec(c):
#         """
#         Generate recommendation based on consequent risk level
        
#         RECOMMENDATIONS:
#             - At Risk → "Targeted support & mentoring"
#             - Stable → "Monitor progress"
#             - Excellent → "Celebrate excellence"
        
#         PARAMETERS:
#             c (str): Consequent string
        
#         RETURNS:
#             str: Recommendation text
        
#         JUSTIFICATION: Provides actionable next steps for educators
#                        Makes system practical, not just informative
#         """
#         if 'At Risk' in risk(c):
#             return "Targeted support & mentoring"
#         if 'Stable' in risk(c):
#             return "Monitor progress"
#         return "Celebrate excellence"
    
#     # -------------------------------------------------------------------------
#     # MAIN LOOP: Process each rule
#     # -------------------------------------------------------------------------
#     for _, row in rules.iterrows():
#         a, c = row['antecedents'], row['consequents']
        
#         # Generate explanation
#         expl.append(explain(a, c))
        
#         # Determine risk level
#         lvl = risk(c)
#         rl.append(lvl)
        
#         # Generate recommendation
#         recs.append(rec(c))
        
#         # -------------------------------------------------------------------------
#         # FIND MATCHING STUDENTS
#         # -------------------------------------------------------------------------
#         # ALGORITHM:
#         # 1. Convert antecedent string to set of items
#         # 2. For each transaction (student):
#         #    a. Check if antecedent is subset of transaction
#         #    b. If yes, add student ID to matched list
#         # 3. Count and store matched students
        
#         ant = set(a.split(', '))  # Convert to set for subset checking
        
#         # Find students whose transaction contains all antecedent items
#         matched = [
#             student_map[i] 
#             for i, txn in enumerate(transactions) 
#             if ant.issubset(set(txn))  # Check if antecedent ⊆ transaction
#         ]
        
#         # Store count and list
#         nums.append(len(matched))
#         mids.append(matched)
        
#         # WHY IMPORTANT? Allows educators to:
#         # 1. Know how many students match pattern
#         # 2. Identify specific students for intervention
#         # 3. Track students across multiple rules
    
#     # -------------------------------------------------------------------------
#     # ADD ENHANCEMENTS AS NEW COLUMNS
#     # -------------------------------------------------------------------------
#     rules['Readable_Explanation'] = expl
#     rules['Risk_Level'] = rl
#     rules['Recommendation'] = recs
#     rules['Num_Matching_Students'] = nums
#     rules['Matching_Student_IDs'] = mids
    
#     return rules

# # WHAT IF REMOVED? Rules would be cryptic and not actionable
# # IMPACT: HIGH - Loses interpretability and practical value for educators


# # =============================================================================
# # FUNCTION: run_apriori_pipeline()
# # =============================================================================
# def run_apriori_pipeline(csv_input, min_support=0.15, min_confidence=0.6, selected_departments=None):
#     """
#     PURPOSE: Master function that orchestrates entire pipeline from CSV to rules
    
#     WHY NEEDED? Provides single entry point for web app to call
#                 Handles entire workflow in correct sequence
    
#     PARAMETERS:
#         csv_input: File path or buffer containing CSV data
#         min_support (float): Minimum support threshold (default 0.15 = 15%)
#         min_confidence (float): Minimum confidence threshold (default 0.6 = 60%)
#         selected_departments (list): Optional department filter
    
#     RETURNS:
#         DataFrame: Enriched rules ready for display
    
#     PIPELINE FLOW:
#         CSV → Read → Filter Departments → Normalize → Preprocess → 
#         Create Transactions → Run Apriori → Enrich Rules → Return
    
#     JUSTIFICATION: Encapsulation - web app doesn't need to know internal steps
#                    Error handling in one place
#                    Consistent interface for different use cases
#     """
#     # STEP 1: Read CSV
#     df = pd.read_csv(csv_input)
    
#     # STEP 2: Filter by departments (if specified)
#     if selected_departments:
#         df = filter_by_departments(df, selected_departments)
    
#     # STEP 3: Check if filtering resulted in empty dataset
#     if df.empty:
#         return pd.DataFrame()  # Return empty rules dataframe
    
#     # STEP 4: Preprocess data (normalize, bin, categorize)
#     df, student_ids = preprocess_multidimensional_data(df)
    
#     # STEP 5: Create transactions
#     txns, smap = create_transaction_dataset(df, student_ids)
    
#     # STEP 6: Run Apriori and generate rules
#     rules, _ = generate_multidimensional_rules(txns, min_support, min_confidence)
    
#     # STEP 7: Enrich rules with explanations and metadata
#     rules = generate_enhancements(rules, txns, smap)
    
#     # STEP 8: Return final rules
#     return rules

# # WHAT IF REMOVED? Web app would need to call all functions individually
# # IMPACT: Medium - Code duplication, harder to maintain, more error-prone


# # =============================================================================
# # FUNCTION: get_limitations()
# # =============================================================================
# def get_limitations():
#     """
#     PURPOSE: Return list of system limitations for display in UI
    
#     RETURNS:
#         list: Human-readable limitation descriptions
    
#     JUSTIFICATION: Transparency - users should know system constraints
#                    Academic integrity - acknowledge limitations upfront
    
#     USAGE: Displayed in sidebar "System Limitations" section
#     """
#     return [
#         "Requires CSV with identifiable StudentID and numeric performance fields.",
#         "Discretization bins are fixed and may not fit all distributions.",
#         "Block detection relies on numeric suffixes (Attendance1, Exam2, etc.).",
#         "Linear regression only uses Attendance vs. Final score currently.",
#         "Does not auto-convert foreign grade scales without mapping.",
#         "See tier legend below for category ranges."
#     ]

# # WHAT IF REMOVED? Users wouldn't be aware of system constraints
# # IMPACT: Low - Doesn't affect functionality, but reduces transparency


# # =============================================================================
# # FUNCTION: calculate_linear_regression()
# # =============================================================================
# def calculate_linear_regression(df):
#     """
#     PURPOSE: Calculate simple linear regression between attendance and final score
    
#     WHY INCLUDED? Provides additional statistical insight beyond rules
#                   Shows correlation strength numerically
    
#     PARAMETERS:
#         df (DataFrame): Preprocessed dataframe
    
#     RETURNS:
#         dict: {'equation': str, 'r_squared': float} or None if not possible
    
#     ALGORITHM:
#         1. Import scipy.stats for linear regression
#         2. Extract Attendance and Final_Score columns
#         3. Drop missing values
#         4. Check if enough data points (>=2)
#         5. Convert to float and run regression
#         6. Return equation and R² value
    
#     JUSTIFICATION: Complements association rules with regression analysis
#                    R² shows how much attendance explains final score variance
    
#     NOTE: Currently only uses Attendance vs Final_Score
#           Could be extended to other variable pairs
#     """
#     try:
#         from scipy import stats
#     except ImportError:
#         return None  # scipy not installed
    
#     # Check if required columns exist
#     if 'Attendance' in df.columns and 'Final_Score' in df.columns:
#         # Extract and clean data
#         sub = df[['Attendance', 'Final_Score']].dropna()
        
#         # Need at least 2 points for regression
#         if len(sub) < 2:
#             return None
        
#         # Convert to float
#         x = sub['Attendance'].astype(float)
#         y = sub['Final_Score'].astype(float)
        
#         # Perform linear regression
#         # Returns: slope, intercept, r_value, p_value, std_err
#         slope, intercept, r, _, _ = stats.linregress(x, y)
        
#         # Format equation and calculate R²
#         return {
#             'equation': f"Final_Score = {slope:.2f}×Attendance + {intercept:.2f}",
#             'r_squared': r**2  # Square of correlation coefficient
#         }
    
#     return None  # Columns not found

# # WHAT IF REMOVED? Loss of regression analysis feature
# # IMPACT: Low - Not core functionality, rules still work fine

# # =============================================================================
# # END OF RULES_BACKEND.PY
# # =============================================================================























# import re
# import pandas as pd
# from mlxtend.frequent_patterns import apriori, association_rules
# from mlxtend.preprocessing import TransactionEncoder

# # ---- Column Mapping Configuration ----
# COLUMN_MAP = {
#     r'student[_\s]*id': 'StudentID',
#     r'attendance[_\s]*\(?(\d+)\)?': 'Attendance{}',
#     r'course[_\s]*work[_\s]*\(?(\d+)\)?%?': 'Coursework{}',
#     r'exam[_\s]*\(?(\d+)\)?': 'Exam{}',
#     r'final[_\s]*grade[_\s]*\(?\d*\)?%?': 'FinalGrade',
#     r'gpa': 'GPA',
#     r'absences?': 'Absences',
#     r'tutor': 'Tutoring',
#     r'parental[_\s]*support': 'ParentalSupport',
#     r'extra[_\s]*curricular': 'Extracurricular',
#     r'sports?': 'Sports',
#     r'music': 'Music',
#     r'volunteer': 'Volunteering',
#     r'department': 'Department',
#     r'major': 'Department',
#     r'course': 'Department'
# }

# def normalize_columns(df):
#     df = df.copy()
#     new_cols = {}
#     for col in df.columns:
#         lower = col.strip().lower()
#         mapped = None
#         for pattern, canon in COLUMN_MAP.items():
#             m = re.match(pattern, lower)
#             if m:
#                 if '{}' in canon and m.groups():
#                     mapped = canon.format(m.group(1))
#                 else:
#                     mapped = canon
#                 break
#         if mapped:
#             new_cols[col] = mapped
#     return df.rename(columns=new_cols)

# def get_departments(df):
#     """Extract unique departments from the dataframe."""
#     # Find department column before normalization
#     dept_col = None
#     for col in df.columns:
#         if col.lower().strip() in ['department', 'major', 'course']:
#             dept_col = col
#             break
    
#     if dept_col:
#         departments = df[dept_col].dropna().unique().tolist()
#         return sorted([str(d).strip() for d in departments])
#     return []

# def filter_by_departments(df, selected_departments):
#     """Filter dataframe by selected departments."""
#     if not selected_departments or selected_departments == ['All'] or 'All' in selected_departments:
#         return df
    
#     # Find department column (case-insensitive, flexible matching)
#     dept_col = None
#     for col in df.columns:
#         if col.lower().strip() in ['department', 'major', 'course']:
#             dept_col = col
#             break
    
#     if dept_col:
#         # Case-insensitive filtering
#         filtered = df[df[dept_col].astype(str).str.strip().isin(selected_departments)].copy()
#         if filtered.empty:
#             print(f"Warning: No students found for departments {selected_departments}")
#         return filtered
    
#     print("Warning: No department column found in dataset")
#     return df

# def preprocess_multidimensional_data(df):
#     df = df.copy().reset_index(drop=True)
#     # Only normalize if not already normalized
#     if 'StudentID' not in df.columns:
#         df = normalize_columns(df)
    
#     if 'StudentID' not in df.columns:
#         raise ValueError("Missing StudentID column")
    
#     student_ids = df['StudentID'].astype(str)
    
#     # Detect blocks - handle both numbered (Attendance1) and non-numbered (Attendance) columns
#     attendance_cols = [col for col in df.columns if 'attendance' in col.lower()]
#     coursework_cols = [col for col in df.columns if 'coursework' in col.lower() or 'assignment' in col.lower()]
#     exam_cols = [col for col in df.columns if 'exam' in col.lower() or 'midterm' in col.lower()]
    
#     # Process attendance columns
#     for a_col in attendance_cols:
#         if a_col in df.columns:
#             df[f'{a_col}_Tier'] = pd.cut(
#                 pd.to_numeric(df[a_col], errors='coerce'),
#                 bins=[-1,60,80,90,100],
#                 labels=['Low','Medium','High','Excellent']
#             )
    
#     # Process coursework/assignment columns
#     for cw_col in coursework_cols:
#         if cw_col in df.columns:
#             df[f'{cw_col}_Tier'] = pd.cut(
#                 pd.to_numeric(df[cw_col], errors='coerce'),
#                 bins=[-1,50,70,90,100],
#                 labels=['D','C','B','A']
#             )
    
#     # Process exam columns
#     for ex_col in exam_cols:
#         if ex_col in df.columns:
#             df[f'{ex_col}_Tier'] = pd.cut(
#                 pd.to_numeric(df[ex_col], errors='coerce'),
#                 bins=[-1,50,70,90,100],
#                 labels=['F','C','B','A']
#             )
    
#     # Handle Final_Score separately
#     if 'Final_Score' in df.columns:
#         df['Final_Score_Tier'] = pd.cut(
#             pd.to_numeric(df['Final_Score'], errors='coerce'),
#             bins=[-1,50,70,90,100],
#             labels=['F','C','B','A']
#         )
    
#     if 'FinalGrade' in df.columns:
#         df['FinalGrade_Tier'] = df['FinalGrade'].astype(str).str.upper().map(
#             lambda x: x if x in ['A','B','C','D','F'] else 'Missing'
#         )
    
#     # Handle Grade column (your dataset has this)
#     if 'Grade' in df.columns:
#         df['Grade_Tier'] = df['Grade'].astype(str).str.upper().map(
#             lambda x: x if x in ['A','B','C','D','F'] else 'Missing'
#         )
    
#     if 'GPA' in df.columns:
#         def map_gpa(g):
#             try:
#                 g = float(g)
#                 if g >= 3.7: return 'A'
#                 if g >= 3.0: return 'B'
#                 if g >= 2.0: return 'C'
#                 if g >= 1.0: return 'D'
#                 return 'F'
#             except:
#                 return 'Missing'
#         df['GPA_Tier'] = df['GPA'].apply(map_gpa)
    
#     if 'Absences' in df.columns:
#         df['Absences_Tier'] = pd.cut(
#             pd.to_numeric(df['Absences'], errors='coerce'),
#             bins=[-1,5,10,20,999],
#             labels=['Low','Moderate','High','VeryHigh']
#         )
    
#     # Handle categorical columns with flexible matching
#     for col in ['Tutoring','ParentalSupport','Extracurricular','Sports','Music','Volunteering',
#                 'Extracurricular_Activities', 'Internet_Access_at_Home']:
#         if col in df.columns:
#             df[col] = df[col].astype(str).str.lower().map(
#                 {'1':'Yes','0':'No','yes':'Yes','no':'No','true':'Yes','false':'No'}
#             ).fillna('No')
    
#     return df, student_ids

# def create_transaction_dataset(df, student_ids):
#     transactions, student_map = [], {}
    
#     for idx, row in df.iterrows():
#         txn = []
#         for col in df.columns:
#             if col.endswith('_Tier') or col in ['Tutoring','ParentalSupport',
#                                                   'Extracurricular','Sports',
#                                                   'Music','Volunteering']:
#                 val = row[col]
#                 if pd.notna(val) and val!='Missing':
#                     txn.append(f"{col}={val}")
        
#         transactions.append(txn)
#         student_map[idx] = student_ids.iloc[idx]
    
#     return transactions, student_map

# def generate_multidimensional_rules(transactions, min_support=0.15, min_confidence=0.6):
#     te = TransactionEncoder()
#     te_ary = te.fit(transactions).transform(transactions)
#     df_enc = pd.DataFrame(te_ary, columns=te.columns_)
    
#     freq = apriori(df_enc, min_support=min_support, use_colnames=True)
#     rules = association_rules(freq, metric="confidence", min_threshold=min_confidence)
    
#     rules['antecedents'] = rules['antecedents'].apply(lambda s: ', '.join(s))
#     rules['consequents'] = rules['consequents'].apply(lambda s: ', '.join(s))
    
#     return rules, df_enc

# # ---- Range Mapping Dictionary ----
# TIER_RANGES = {
#     'Attendance': {
#         'Low': '0-60%',
#         'Medium': '61-80%',
#         'High': '81-90%',
#         'Excellent': '91-100%'
#     },
#     'Coursework': {
#         'D': '0-50%',
#         'C': '51-70%',
#         'B': '71-90%',
#         'A': '91-100%'
#     },
#     'Assignments': {
#         'D': '0-50%',
#         'C': '51-70%',
#         'B': '71-90%',
#         'A': '91-100%'
#     },
#     'Exam': {
#         'F': '0-50%',
#         'C': '51-70%',
#         'B': '71-90%',
#         'A': '91-100%'
#     },
#     'Midterm': {
#         'F': '0-50%',
#         'C': '51-70%',
#         'B': '71-90%',
#         'A': '91-100%'
#     },
#     'Final_Score': {
#         'F': '0-50%',
#         'C': '51-70%',
#         'B': '71-90%',
#         'A': '91-100%'
#     },
#     'Grade': {
#         'F': '0-50%',
#         'D': '51-60%',
#         'C': '61-70%',
#         'B': '71-90%',
#         'A': '91-100%'
#     },
#     'GPA': {
#         'F': '<1.0',
#         'D': '1.0-1.9',
#         'C': '2.0-2.9',
#         'B': '3.0-3.6',
#         'A': '3.7-4.0'
#     },
#     'Absences': {
#         'Low': '0-5',
#         'Moderate': '6-10',
#         'High': '11-20',
#         'VeryHigh': '21+'
#     }
# }

# def get_tier_legend():
#     """Return formatted legend of all tier ranges."""
#     return TIER_RANGES

# def format_item_with_range(item_str):
#     """Convert 'Attendance (%)_Tier=Low' to 'Attendance=Low (0-60%)'."""
#     if '=' not in item_str:
#         return item_str
    
#     parts = item_str.split('=')
#     if len(parts) != 2:
#         return item_str
    
#     attr, value = parts
    
#     # Clean up attribute name
#     attr_clean = attr.replace('_Tier', '').replace('(%)', '').replace('_', ' ').strip()
    
#     # Find matching range
#     for category, ranges in TIER_RANGES.items():
#         if category.lower() in attr_clean.lower():
#             if value in ranges:
#                 return f"{attr_clean}={value} ({ranges[value]})"
    
#     # If it's Yes/No, return without range
#     if value in ['Yes', 'No']:
#         return f"{attr_clean}={value}"
    
#     return item_str

# def generate_enhancements(rules, transactions, student_map):
#     expl, rl, recs, nums, mids = [], [], [], [], []
    
#     def explain(a, c):
#         """Generate human-readable explanation with ranges."""
#         ant_items = [item.strip() for item in a.split(',')]
#         cons_items = [item.strip() for item in c.split(',')]
        
#         # Format antecedents
#         ant_formatted = []
#         for item in ant_items:
#             formatted = format_item_with_range(item)
#             # Make it more natural
#             formatted = formatted.replace('=', ': ').replace('_', ' ')
#             ant_formatted.append(formatted)
        
#         # Format consequents
#         cons_formatted = []
#         for item in cons_items:
#             formatted = format_item_with_range(item)
#             formatted = formatted.replace('=', ': ').replace('_', ' ')
#             cons_formatted.append(formatted)
        
#         ant_text = ' and '.join(ant_formatted)
#         cons_text = ' and '.join(cons_formatted)
        
#         return f"If a student has {ant_text}, they likely have {cons_text}."
    
#     def risk(c):
#         if any(x in c for x in ['F','D','VeryHigh']): return "At Risk"
#         if any(x in c for x in ['C','Moderate','High']): return "Stable"
#         if any(x in c for x in ['B','A','Low','Excellent']): return "Excellent"
#         return "Unknown"
    
#     def rec(c):
#         if 'At Risk' in risk(c): return "Targeted support & mentoring"
#         if 'Stable' in risk(c): return "Monitor progress"
#         return "Celebrate excellence"
    
#     for _, row in rules.iterrows():
#         a, c = row['antecedents'], row['consequents']
#         expl.append(explain(a, c))
#         lvl = risk(c)
#         rl.append(lvl)
#         recs.append(rec(c))
        
#         ant = set(a.split(', '))
#         matched = [student_map[i] for i, txn in enumerate(transactions) if ant.issubset(set(txn))]
#         nums.append(len(matched))
#         mids.append(matched)
    
#     rules['Readable_Explanation'] = expl
#     rules['Risk_Level'] = rl
#     rules['Recommendation'] = recs
#     rules['Num_Matching_Students']= nums
#     rules['Matching_Student_IDs'] = mids
    
#     return rules

# def run_apriori_pipeline(csv_input, min_support=0.15, min_confidence=0.6, selected_departments=None):
#     df = pd.read_csv(csv_input)
    
#     # Filter by departments if specified
#     if selected_departments:
#         df = filter_by_departments(df, selected_departments)
    
#     if df.empty:
#         return pd.DataFrame()
    
#     df, student_ids = preprocess_multidimensional_data(df)
#     txns, smap = create_transaction_dataset(df, student_ids)
#     rules, _ = generate_multidimensional_rules(txns, min_support, min_confidence)
#     rules = generate_enhancements(rules, txns, smap)
    
#     return rules

# def get_limitations():
#     return [
#         "Requires CSV with identifiable StudentID and numeric performance fields.",
#         "Discretization bins are fixed and may not fit all distributions.",
#         "Block detection relies on numeric suffixes (Attendance1, Exam2, etc.).",
#         "Linear regression only uses Attendance vs. Final score currently.",
#         "Does not auto-convert foreign grade scales without mapping."
#     ]

# def calculate_linear_regression(df):
#     try:
#         from scipy import stats
#     except ImportError:
#         return None
    
#     if 'Attendance' in df.columns and 'Final_Score' in df.columns:
#         sub = df[['Attendance','Final_Score']].dropna()
#         if len(sub) < 2: return None
        
#         x = sub['Attendance'].astype(float)
#         y = sub['Final_Score'].astype(float)
#         slope, intercept, r, _, _ = stats.linregress(x, y)
        
#         return {'equation': f"Final_Score = {slope:.2f}×Attendance + {intercept:.2f}",
#                 'r_squared': r**2}
    
#     return None




















# import re
# import pandas as pd
# from mlxtend.frequent_patterns import apriori, association_rules
# from mlxtend.preprocessing import TransactionEncoder

# # --- Column Mapping Configuration ---
# COLUMN_MAP = {
#     r'student[_\s]*id': 'StudentID',
#     r'attendance[_\s]*\(?(\d+)\)?': 'Attendance{}',
#     r'course[_\s]*work[_\s]*\(?(\d+)\)?%?': 'Coursework{}',
#     r'exam[_\s]*\(?(\d+)\)?': 'Exam{}',
#     r'final[_\s]*grade[_\s]*\(?\d*\)?%?': 'FinalGrade',
#     r'gpa': 'GPA',
#     r'absences?': 'Absences',
#     r'tutor': 'Tutoring',
#     r'parental[_\s]*support': 'ParentalSupport',
#     r'extra[_\s]*curricular': 'Extracurricular',
#     r'sports?': 'Sports',
#     r'music': 'Music',
#     r'volunteer': 'Volunteering'
# }

# def normalize_columns(df):
#     df = df.copy()
#     new_cols = {}
#     for col in df.columns:
#         lower = col.strip().lower()
#         mapped = None
#         for pattern, canon in COLUMN_MAP.items():
#             m = re.match(pattern, lower)
#             if m:
#                 if '{}' in canon and m.groups():
#                     mapped = canon.format(m.group(1))
#                 else:
#                     mapped = canon
#                 break
#         if mapped:
#             new_cols[col] = mapped
#     return df.rename(columns=new_cols)

# def preprocess_multidimensional_data(df):
#     df = df.copy().reset_index(drop=True)
#     df = normalize_columns(df)

#     if 'StudentID' not in df.columns:
#         raise ValueError("Missing StudentID column")
#     student_ids = df['StudentID'].astype(str)

#     # Detect blocks
#     block_idxs = sorted({int(re.search(r'(\d+)', col).group(1))
#                          for col in df.columns if re.match(r'Attendance\d+', col)})

#     for i in block_idxs:
#         a_col, cw_col, ex_col = f'Attendance{i}', f'Coursework{i}', f'Exam{i}'
#         if a_col in df.columns:
#             df[f'{a_col}_Tier'] = pd.cut(
#                 pd.to_numeric(df[a_col], errors='coerce'),
#                 bins=[-1,60,80,90,100],
#                 labels=['Low','Medium','High','Excellent']
#             )
#         if cw_col in df.columns:
#             df[f'{cw_col}_Tier'] = pd.cut(
#                 pd.to_numeric(df[cw_col], errors='coerce'),
#                 bins=[-1,50,70,90,100],
#                 labels=['D','C','B','A']
#             )
#         if ex_col in df.columns:
#             df[f'{ex_col}_Tier'] = pd.cut(
#                 pd.to_numeric(df[ex_col], errors='coerce'),
#                 bins=[-1,50,70,90,100],
#                 labels=['F','C','B','A']
#             )

#     if 'FinalGrade' in df.columns:
#         df['FinalGrade_Tier'] = df['FinalGrade'].astype(str).str.upper().map(
#             lambda x: x if x in ['A','B','C','D','F'] else 'Missing'
#         )
#     if 'GPA' in df.columns:
#         def map_gpa(g):
#             try:
#                 g = float(g)
#                 if g >= 3.7: return 'A'
#                 if g >= 3.0: return 'B'
#                 if g >= 2.0: return 'C'
#                 if g >= 1.0: return 'D'
#                 return 'F'
#             except:
#                 return 'Missing'
#         df['GPA_Tier'] = df['GPA'].apply(map_gpa)
#     if 'Absences' in df.columns:
#         df['Absences_Tier'] = pd.cut(
#             pd.to_numeric(df['Absences'], errors='coerce'),
#             bins=[-1,5,10,20,999],
#             labels=['Low','Moderate','High','VeryHigh']
#         )

#     for col in ['Tutoring','ParentalSupport','Extracurricular','Sports','Music','Volunteering']:
#         if col in df.columns:
#             df[col] = df[col].astype(str).map(
#                 {'1':'Yes','0':'No','yes':'Yes','no':'No'}
#             ).fillna('No')

#     return df, student_ids

# def create_transaction_dataset(df, student_ids):
#     transactions, student_map = [], {}
#     for idx, row in df.iterrows():
#         txn = []
#         for col in df.columns:
#             if col.endswith('_Tier') or col in ['Tutoring','ParentalSupport',
#                                                'Extracurricular','Sports',
#                                                'Music','Volunteering']:
#                 val = row[col]
#                 if pd.notna(val) and val!='Missing':
#                     txn.append(f"{col}={val}")
#         transactions.append(txn)
#         student_map[idx] = student_ids.iloc[idx]
#     return transactions, student_map

# def generate_multidimensional_rules(transactions, min_support=0.15, min_confidence=0.6):
#     te = TransactionEncoder()
#     te_ary = te.fit(transactions).transform(transactions)
#     df_enc = pd.DataFrame(te_ary, columns=te.columns_)
#     freq = apriori(df_enc, min_support=min_support, use_colnames=True)
#     rules = association_rules(freq, metric="confidence", min_threshold=min_confidence)
#     rules['antecedents'] = rules['antecedents'].apply(lambda s: ', '.join(s))
#     rules['consequents'] = rules['consequents'].apply(lambda s: ', '.join(s))
#     return rules, df_enc

# def generate_enhancements(rules, transactions, student_map):
#     expl, rl, recs, nums, mids = [], [], [], [], []
#     def explain(a,c): return f"If a student has {a}, they likely have {c}."
#     def risk(c):
#         if any(x in c for x in ['F','D','VeryHigh']): return "At Risk"
#         if any(x in c for x in ['C','Moderate','High']): return "Stable"
#         if any(x in c for x in ['B','A','Low','Excellent']): return "Excellent"
#         return "Unknown"
#     def rec(c):
#         if 'At Risk' in risk(c): return "Targeted support & mentoring"
#         if 'Stable' in risk(c): return "Monitor progress"
#         return "Celebrate excellence"

#     for _, row in rules.iterrows():
#         a, c = row['antecedents'], row['consequents']
#         expl.append(explain(a,c))
#         lvl = risk(c)
#         rl.append(lvl)
#         recs.append(rec(c))
#         ant = set(a.split(', '))
#         matched = [student_map[i] for i, txn in enumerate(transactions) if ant.issubset(set(txn))]
#         nums.append(len(matched))
#         mids.append(matched)
#     rules['Readable_Explanation'] = expl
#     rules['Risk_Level']           = rl
#     rules['Recommendation']       = recs
#     rules['Num_Matching_Students']= nums
#     rules['Matching_Student_IDs'] = mids
#     return rules

# def run_apriori_pipeline(csv_input, min_support=0.15, min_confidence=0.6):
#     df = pd.read_csv(csv_input)
#     df, student_ids = preprocess_multidimensional_data(df)
#     txns, smap = create_transaction_dataset(df, student_ids)
#     rules, _ = generate_multidimensional_rules(txns, min_support, min_confidence)
#     rules = generate_enhancements(rules, txns, smap)
#     return rules

# def get_limitations():
#     return [
#         "Requires CSV with identifiable StudentID and numeric performance fields.",
#         "Discretization bins are fixed and may not fit all distributions.",
#         "Block detection relies on numeric suffixes (Attendance1, Exam2, etc.).",
#         "Linear regression only uses Attendance vs. Final score currently.",
#         "Does not auto-convert foreign grade scales without mapping."
#     ]

# def calculate_linear_regression(df):
#     try:
#         from scipy import stats
#     except ImportError:
#         return None
#     if 'Attendance' in df.columns and 'Final_Score' in df.columns:
#         sub = df[['Attendance','Final_Score']].dropna()
#         if len(sub) < 2: return None
#         x = sub['Attendance'].astype(float)
#         y = sub['Final_Score'].astype(float)
#         slope, intercept, r, _, _ = stats.linregress(x, y)
#         return {'equation': f"Final_Score = {slope:.2f}×Attendance + {intercept:.2f}",
#                 'r_squared': r**2}
#     return None










































































