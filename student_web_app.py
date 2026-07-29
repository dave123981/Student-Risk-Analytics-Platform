import streamlit as st
import pandas as pd
from io import StringIO
import plotly.express as px

st.set_page_config(page_title="Enterprise Student Risk & Anomaly Platform", layout="wide")
st.title("🎯 Enterprise Student Analytics & Anomaly Detection Engine")

# Inject professional layout styling
st.markdown("""
    <style>
    .reportview-container { background: #F8FAFC; }
    button[role="tab"] { font-size: 18px !important; min-width: 180px; }
    </style>
""", unsafe_allow_html=True)

from rules_backend import (
    preprocess_multidimensional_data, create_transaction_dataset,
    generate_multidimensional_rules, generate_enhancements,
    analyze_student_outliers, get_departments, filter_by_departments, get_tier_legend, get_limitations
)

# Global Sidebar Controls
st.sidebar.header("📊 Core Engine Settings")
algo_choice = st.sidebar.selectbox("Core Mining Architecture", ["FP-Growth", "Apriori"])
min_support = st.sidebar.slider("Minimum Support Threshold", 0.01, 1.0, 0.15, 0.01)
min_confidence = st.sidebar.slider("Minimum Confidence Threshold", 0.1, 1.0, 0.6, 0.05)

with st.sidebar.expander("📝 Structural Metadata Legend"):
    st.json(get_tier_legend())

# Tab layout setup
tab_data, tab_visuals, tab_ar, tab_anomalies = st.tabs(["📁 Data Ingestion", "📈 Visual Analytics", "📋 Pattern Mining", "🚨 Anomaly Hub"])

uploaded_file = st.file_uploader("Upload Student Registry Cohort (CSV)", type=["csv"])

if uploaded_file is not None:
    # Persist frames inside current session execution context
    raw_df = pd.read_csv(uploaded_file)
    raw_df.columns = [c.strip() for c in raw_df.columns]
    
    # Sync canonical attributes immediately
    from rules_backend import normalize_columns
    normalized_df = normalize_columns(raw_df)
    
    # Active departments extraction
    departments = get_departments(raw_df)
    
    with tab_data:
        st.subheader("Data Registry Sample View")
        st.dataframe(normalized_df.head(100), use_container_width=True)
        
    with tab_ar:
        st.subheader("Algorithmic Rule Contextualizer")
        selected_depts = st.multiselect("Department Level Partitioning", ['All'] + departments, default=['All'])
        
        filtered_df = filter_by_departments(raw_df, selected_depts)
        
        # Pipeline Process Execute
        prep_df, s_ids = preprocess_multidimensional_data(filtered_df)
        txns, smap = create_transaction_dataset(prep_df, s_ids)
        rules_raw, enc_df = generate_multidimensional_rules(txns, min_support, min_confidence, use_algorithm=algo_choice)
        rules_df = generate_enhancements(rules_raw, txns, smap)
        
        if not rules_df.empty:
            st.dataframe(rules_df[['Readable_Explanation', 'support', 'confidence', 'lift', 'Risk_Level']], use_container_width=True)
        else:
            st.warning("No patterns converged at this support threshold level.")

    with tab_visuals:
        # 1. Boxplot: Stress Level vs Grades
        if 'Grade' in normalized_df.columns and 'Stress_Level (1-10)' in normalized_df.columns:
            fig_box = px.box(normalized_df, x="Grade", y="Stress_Level (1-10)", color="Grade", title="Stress Level Distribution Across Grade Tiers")
            st.plotly_chart(fig_box, use_container_width=True)
            
        # 2. Bar Chart: Average Scores by Department
        if 'Department' in normalized_df.columns and 'Total_Score' in normalized_df.columns:
            dept_scores = normalized_df.groupby('Department').mean().reset_index()
            fig_bar = px.bar(dept_scores, x='Department', y='Total_Score', color='Department', title="Average Systemic Performance by Department")
            st.plotly_chart(fig_bar, use_container_width=True)

        # 3. Correlation Heatmap (Numerical Data Only)
        st.markdown("### 🧬 Multi-Variable Correlation Matrix")
        numeric_df = normalized_df.select_dtypes(include=['float64', 'int64'])
        if not numeric_df.empty:
            corr_matrix = numeric_df.corr()
            fig_heat = px.imshow(corr_matrix, text_auto=True, aspect="auto", title="Feature Correlation Heatmap")
            st.plotly_chart(fig_heat, use_container_width=True)

        st.subheader("Cohort System Distribution Indicators")
        if 'Final_Score' in normalized_df.columns:
            fig_hist = px.histogram(normalized_df, x="Final_Score", color="Department" if "Department" in normalized_df.columns else None, title="Scholastic Output Density Curve")
            st.plotly_chart(fig_hist, use_container_width=True)
        if not rules_df.empty:
            fig_scatter = px.scatter(rules_df, x="support", y="confidence", color="lift", size="Num_Matching_Students", title="Pattern Density Scatter Matrix", hover_data=['Readable_Explanation'])
            st.plotly_chart(fig_scatter, use_container_width=True)

    with tab_anomalies:
        st.subheader("🛑 Systemic Anomalies & Rule Violators")
        st.write("This hub flags records that break or evade predicted institutional patterns—ideal for identifying resilient learners or unique outliers.")
        
        uncovered_df, exceptions_df = analyze_student_outliers(rules_df, txns, smap, normalized_df)
        
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("### 🔍 Category 1: Uncovered Students")
            st.caption("Students who do not trigger even a single structural pattern trend in the system.")
            if not uncovered_df.empty:
                st.dataframe(uncovered_df[['StudentID', 'Department', 'Total_Score', 'Grade']], use_container_width=True)
            else:
                st.success("All student data neatly follows systemic rule logic blocks.")
                
        with c2:
            st.markdown("### ⚡ Category 2: Exception Records")
            st.caption("Students who trigger the 'IF' statement condition but achieve a completely different 'THEN' outcome.")
            if not exceptions_df.empty:
                st.dataframe(exceptions_df, use_container_width=True)
            else:
                st.success("No behavioral exception profiles found.")
else:
    st.info("Please load an active student cohort data registry file (.csv) to configure runtime variables.")




















# # =============================================================================
# # STUDENT_WEB_APP.PY - STREAMLIT WEB INTERFACE FOR ASSOCIATION RULE MINING
# # =============================================================================
# # PURPOSE: User-facing web interface for uploading data, running Apriori, and viewing results
# # AUTHOR: David King
# # UNIVERSITY: University of Buckingham
# # FRAMEWORK: Streamlit (chosen for rapid prototyping and interactive widgets)
# # =============================================================================

# # -----------------------------------------------------------------------------
# # IMPORTS
# # -----------------------------------------------------------------------------
# import streamlit as st  # Web framework - creates entire UI with Python
# import pandas as pd     # Data manipulation
# from io import StringIO # For handling CSV data in memory
# import plotly.express as px  # Interactive visualizations

# # WHY STREAMLIT? 
# # - Fast prototyping (no HTML/CSS/JavaScript needed)
# # - Automatic reactivity (UI updates when variables change)
# # - Built-in widgets (sliders, file uploaders, etc.)
# # - Perfect for data science applications
# # ALTERNATIVES CONSIDERED: Flask (too complex), Django (overkill), Dash (similar but more code)

# # WHY PLOTLY?
# # - Interactive charts (zoom, hover, pan)
# # - Professional appearance
# # - Easy export to PNG
# # ALTERNATIVES: Matplotlib (static), Seaborn (static), Altair (less interactive)


# # =============================================================================
# # PAGE CONFIGURATION - MUST BE FIRST STREAMLIT COMMAND
# # =============================================================================
# # CRITICAL: set_page_config() must be called before any other Streamlit command
# # WHY? Streamlit requirement - sets browser tab title, layout, icon
# st.set_page_config(
#     page_title="🎓 Student Monitoring Dashboard",  # Browser tab title
#     layout="wide"  # Use full browser width instead of narrow column
# )

# # WHAT IF REMOVED? Default narrow layout, generic title
# # IMPACT: Low functionality, but poor UX (wasted screen space)


# # =============================================================================
# # CUSTOM CSS STYLING
# # =============================================================================
# # PURPOSE: Override default Streamlit styles for better appearance
# # METHOD: Inject custom CSS using st.markdown() with unsafe_allow_html=True
# st.markdown(
#     """
#     <style>
#     /* Overall app font */
#     .stApp, .block-container { font-size:16px; }
    
#     /* Header sizes */
#     h1 { font-size:34px !important; }
#     h2 { font-size:26px !important; }
#     h3 { font-size:20px !important; }
    
#     /* Tab button styling */
#     button[role="tab"] {
#         font-size:18px !important;
#         padding:10px 18px !important;
#         min-width:160px;
#     }
    
#     /* DataFrame text size */
#     [data-testid="stDataFrame"] { font-size:15px; }
    
#     /* Sidebar header sizing */
#     .css-1d391kg h2 { font-size:18px !important; }
#     </style>
#     """,
#     unsafe_allow_html=True,  # Required to inject HTML/CSS
# )

# # WHY CUSTOM CSS? Streamlit's defaults are too small for presentation
# # JUSTIFICATION: Better readability, professional appearance
# # WHAT IF REMOVED? Tiny text, cramped interface
# # IMPACT: Medium - Affects UX but not functionality


# # =============================================================================
# # MAIN TITLE
# # =============================================================================
# st.title("🎓 Student Performance Monitoring & Prediction System")

# # CREATES: Large centered title at top of page


# # =============================================================================
# # BACKEND IMPORT WITH ERROR HANDLING
# # =============================================================================
# # PURPOSE: Import all functions from rules_backend.py
# # ERROR HANDLING: If import fails, define fallback functions to prevent crash
# try:
#     from rules_backend import (
#         run_apriori_pipeline,      # Main pipeline function
#         get_limitations,           # System limitations list
#         calculate_linear_regression,  # Optional regression analysis
#         get_departments,           # Extract department list
#         normalize_columns,         # Column standardization
#         get_tier_legend           # Tier ranges dictionary
#     )
# except Exception as e:
#     # If import fails, show error to user
#     st.error(f"Could not import backend helpers from rules_backend.py: {e}")
    
#     # Define fallback functions that raise errors
#     # WHY? Prevents cryptic "function not defined" errors later
#     def run_apriori_pipeline(csv_buf, min_support, min_confidence, selected_departments=None):
#         raise RuntimeError("rules_backend.run_apriori_pipeline not available.")
#     def get_limitations():
#         return ["rules_backend.get_limitations not available."]
#     def calculate_linear_regression(df):
#         return None
#     def get_departments(df):
#         return []
#     def normalize_columns(df):
#         return df
#     def get_tier_legend():
#         return {}

# # WHAT IF REMOVED? Cryptic errors if backend missing
# # IMPACT: Medium - Better error messages help debugging


# # =============================================================================
# # SIDEBAR: GLOBAL PARAMETERS
# # =============================================================================
# # PURPOSE: Sidebar contains settings that apply across all tabs
# # LOCATION: Left side of screen, collapsible

# st.sidebar.header("⚙️ Analysis Parameters")

# # Default parameter values
# default_support = 0.15     # 15% minimum frequency
# default_confidence = 0.6   # 60% minimum reliability

# # SLIDER 1: Minimum Support
# # CREATES: Horizontal slider widget in sidebar
# min_support = st.sidebar.slider(
#     "Default Minimum Support",  # Label above slider
#     0.01,           # Minimum value (1%)
#     1.0,            # Maximum value (100%)
#     default_support,  # Initial value
#     0.01            # Step size (changes by 1%)
# )

# # JUSTIFICATION for slider:
# # - Visual feedback (see value as you drag)
# # - Prevents invalid inputs (constrained to 0.01-1.0)
# # - Easy to experiment with different values
# # WHY these limits? Support below 1% finds too many rare patterns (noise)
# #                   Support above 100% is impossible

# # SLIDER 2: Minimum Confidence
# min_confidence = st.sidebar.slider(
#     "Default Minimum Confidence",
#     0.01,
#     1.0,
#     default_confidence,
#     0.01
# )

# # WHY separate sliders? Support and confidence serve different purposes:
# # - Support: Filters by frequency (how common is pattern?)
# # - Confidence: Filters by reliability (how often is rule correct?)

# # WHAT IF REMOVED? Users couldn't adjust thresholds, stuck with defaults
# # IMPACT: High - Flexibility is key for experimentation

# # -------------------------------------------------------------------------
# # EXPANDABLE SECTION: System Limitations
# # -------------------------------------------------------------------------
# # PURPOSE: Show limitations without cluttering sidebar
# # CREATES: Clickable section that expands to show list
# with st.sidebar.expander("⚠️ System Limitations"):
#     for lim in get_limitations():
#         st.write("• " + lim)

# # WHY expander? Important info but not always needed - hide by default
# # ACADEMIC IMPORTANCE: Showing limitations demonstrates critical thinking

# # -------------------------------------------------------------------------
# # EXPANDABLE SECTION: Tier Ranges Legend
# # -------------------------------------------------------------------------
# # PURPOSE: Quick reference for what tier labels mean
# # CREATES: Collapsible section showing all ranges
# with st.sidebar.expander("📊 Tier Ranges Legend", expanded=False):
#     st.markdown("**Category Ranges Used:**")
#     legend = get_tier_legend()
    
#     # Loop through each category (Attendance, Grades, etc.)
#     for category, ranges in legend.items():
#         st.markdown(f"**{category}:**")
#         # Show each tier and its range
#         for tier, range_val in ranges.items():
#             st.write(f"  • {tier}: {range_val}")
#         st.write("")  # Blank line between categories

# # WHY expandable? Reference material - not needed constantly
# # JUSTIFICATION: Helps users interpret rules without cluttering interface


# # =============================================================================
# # SESSION STATE INITIALIZATION
# # =============================================================================
# # PURPOSE: Store data persistently across reruns
# # WHY NEEDED? Streamlit reruns entire script on every interaction
# #             Session state preserves variables between reruns

# # WHAT IS SESSION STATE?
# # - Dictionary-like object that persists across reruns
# # - st.session_state.df stores dataframe even after button click
# # - Without it, uploaded data would disappear on every interaction

# if "df" not in st.session_state:
#     st.session_state.df = None  # Processed dataframe

# if "raw_df" not in st.session_state:
#     st.session_state.raw_df = None  # Original uploaded dataframe

# if "rules_df" not in st.session_state:
#     st.session_state.rules_df = None  # Generated rules

# if "data_loaded" not in st.session_state:
#     st.session_state.data_loaded = False  # Flag: is data loaded?

# if "last_support" not in st.session_state:
#     st.session_state.last_support = min_support  # Last used support value

# if "last_confidence" not in st.session_state:
#     st.session_state.last_confidence = min_confidence  # Last used confidence

# if "available_departments" not in st.session_state:
#     st.session_state.available_departments = []  # List of departments in data

# if "selected_departments" not in st.session_state:
#     st.session_state.selected_departments = []  # Currently selected departments

# # WHAT IF REMOVED? Data lost on every interaction, app unusable
# # IMPACT: CRITICAL - Session state is fundamental to Streamlit apps


# # =============================================================================
# # UTILITY FUNCTIONS
# # =============================================================================

# def export_plotly_png(fig, filename="chart.png"):
#     """
#     PURPOSE: Add download button for saving chart as PNG
    
#     PARAMETERS:
#         fig: Plotly figure object
#         filename: Suggested filename for download
    
#     CREATES: Download button below chart
    
#     ALGORITHM:
#         1. Try to convert figure to PNG using kaleido library
#         2. If successful, create download button
#         3. If kaleido not installed, show warning
    
#     JUSTIFICATION: Enables users to include charts in reports/presentations
#     """
#     try:
#         img_bytes = fig.to_image(format="png")  # Requires kaleido library
#         st.download_button(
#             "📥 Export chart as PNG",
#             data=img_bytes,
#             file_name=filename,
#             mime="image/png"
#         )
#     except Exception:
#         # Kaleido not installed or conversion failed
#         st.warning("Export to PNG requires 'kaleido'. Install with: pip install kaleido")

# # WHAT IF REMOVED? Users can't save charts, must screenshot
# # IMPACT: Low - Convenience feature, not essential


# def choose_group_column(df, candidates):
#     """
#     PURPOSE: Find first available grouping column from candidate list
    
#     EXAMPLE: choose_group_column(df, ["Major", "Department", "Course"])
#              Returns "Department" if it exists, else "Course", else None
    
#     PARAMETERS:
#         df: DataFrame to search
#         candidates: List of column names to try in order
    
#     RETURNS:
#         str: First matching column name, or None if none found
    
#     JUSTIFICATION: Handles variations in column naming across datasets
#                    Makes visualizations robust to different CSV formats
#     """
#     for c in candidates:
#         if c in df.columns:
#             return c  # Return first match
#     return None  # No match found

# # WHAT IF REMOVED? Visualizations would fail if expected column missing
# # IMPACT: Medium - Makes code more brittle


# # =============================================================================
# # TAB CREATION - THREE-TAB INTERFACE
# # =============================================================================
# # PURPOSE: Organize interface into logical sections
# # CREATES: Three clickable tabs at top of main area
# tab_data, tab_visuals, tab_ar = st.tabs([
#     "📁 Data",              # Tab 1: Upload and preview
#     "📈 Visuals",           # Tab 2: Charts and graphs
#     "📋 Association Rules"  # Tab 3: Rule mining and results
# ])

# # WHY TABS? 
# # - Cleaner than scrolling through long page
# # - Logical workflow: Data → Visuals → Rules
# # - Reduces cognitive load (focus on one task at a time)

# # ALTERNATIVE CONSIDERED: Sidebar navigation
# # WHY TABS BETTER? More space for content, clearer visual hierarchy


# # =============================================================================
# # TAB 1: DATA UPLOAD AND PREVIEW
# # =============================================================================
# with tab_data:
#     st.header("Upload and preview dataset")
#     st.write("Upload a CSV file containing student performance data. After uploading press **Load dataset** to prepare data for analysis.")
    
#     # Create two columns for layout
#     col1, col2 = st.columns([2, 1])  # 2:1 ratio (left column wider)
    
#     # -------------------------------------------------------------------------
#     # LEFT COLUMN: File Uploader
#     # -------------------------------------------------------------------------
#     with col1:
#         # FILE UPLOADER WIDGET
#         # CREATES: "Browse files" button and drag-drop area
#         uploaded_file = st.file_uploader(
#             "Choose CSV file",      # Label
#             type=["csv"]            # Only accept CSV files
#         )
#         # RETURNS: File-like object if file uploaded, None otherwise
#         # USER SEES: Button to browse, or drag-and-drop zone
    
#     # -------------------------------------------------------------------------
#     # RIGHT COLUMN: Optional Dataset Label
#     # -------------------------------------------------------------------------
#     with col2:
#         # TEXT INPUT WIDGET
#         # CREATES: Single-line text box
#         dataset_label = st.text_input(
#             "Dataset label / description (optional)",
#             key="dataset_label"  # Unique key for session state
#         )
#         # JUSTIFICATION: Helps users track which dataset they're analyzing
#         # WHAT IF REMOVED? No impact on functionality, just convenience
    
#     # -------------------------------------------------------------------------
#     # EXPANDABLE HELP SECTION
#     # -------------------------------------------------------------------------
#     # PURPOSE: Show expected column format without cluttering interface
#     with st.expander("Expected columns (examples) - click to expand"):
#         st.markdown("""
#         **Recommended column names** (the app maps common variants):
#         - StudentID / Student_ID
#         - Major / Department / Course1
#         - Attendance / Attendance1
#         - Course work(1)% / Coursework1
#         - Exam(1) / Exam1
#         - Final_Score / Final Grade / Final_Grade
#         - Absences, GPA, HasTutor, Extracurricular
#         """)
    
#     # -------------------------------------------------------------------------
#     # FILE UPLOAD HANDLING
#     # -------------------------------------------------------------------------
#     if uploaded_file is not None:
#         # File has been uploaded
#         st.success("File uploaded --- click **Load dataset** to parse and run Apriori (first run might take a few seconds).")
        
#         # LOAD DATASET BUTTON
#         # CREATES: Button that triggers data processing
#         if st.button("Load dataset"):
#             try:
#                 # STEP 1: Read CSV into dataframe
#                 df = pd.read_csv(uploaded_file)
#                 df.columns = [c.strip() for c in df.columns]  # Remove whitespace from column names
                
#                 # STEP 2: Store in session state
#                 st.session_state.raw_df = df.copy()  # Keep original
#                 st.session_state.df = df  # Working copy
#                 st.session_state.data_loaded = True  # Set flag
                
#                 # STEP 3: Extract departments from dataset
#                 departments = get_departments(df)
#                 st.session_state.available_departments = departments
#                 st.session_state.selected_departments = ['All']  # Default to all
                
#                 # STEP 4: Run Apriori pipeline once with default parameters
#                 # WHY? Gives immediate results so user sees something works
#                 buf = StringIO()  # Create in-memory buffer
#                 df.to_csv(buf, index=False)  # Write dataframe to buffer as CSV
#                 buf.seek(0)  # Reset buffer position to start
                
#                 # Call backend pipeline
#                 rules_df = run_apriori_pipeline(
#                     buf, 
#                     min_support=min_support, 
#                     min_confidence=min_confidence, 
#                     selected_departments=None  # None = all departments
#                 )
                
#                 # Store results
#                 st.session_state.rules_df = rules_df if rules_df is not None else pd.DataFrame()
#                 st.session_state.last_support = min_support
#                 st.session_state.last_confidence = min_confidence
                
#                 st.success("Dataset loaded and Apriori executed (defaults used).")
                
#                 # Show departments found
#                 if departments:
#                     st.info(f"Found {len(departments)} departments: {', '.join(departments[:5])}{'...' if len(departments) > 5 else ''}")
                
#             except Exception as e:
#                 # Error occurred during loading
#                 st.error("Failed to load dataset: " + str(e))
#                 st.session_state.data_loaded = False
    
#     else:
#         # No file uploaded yet
#         st.info("No file selected yet. Use the Browse button above to select a CSV file from your device.")
    
#     # -------------------------------------------------------------------------
#     # DATASET PREVIEW
#     # -------------------------------------------------------------------------
#     # Show preview only if data has been loaded
#     if st.session_state.data_loaded and st.session_state.df is not None:
#         st.markdown("**Dataset preview (first 200 rows)**")
#         # DATAFRAME WIDGET: Interactive table with sorting, scrolling
#         st.dataframe(
#             st.session_state.df.head(200),  # First 200 rows
#             height=300  # Fixed height with scrollbar
#         )
#         # WHY 200 rows? Enough to verify structure, not overwhelming
#         # WHAT IF REMOVED? Users can't verify data loaded correctly
#         # IMPACT: Medium - Important for debugging data issues

# # UI-TO-CODE MAPPING FOR TAB 1:
# # - File upload button → st.file_uploader()
# # - "Load dataset" button → st.button("Load dataset")
# # - Success message → st.success()
# # - Dataset preview table → st.dataframe()


# # =============================================================================
# # TAB 2: VISUALIZATIONS
# # =============================================================================
# with tab_visuals:
#     st.header("Visualizations")
    
#     # Check if data is loaded
#     if not st.session_state.data_loaded or st.session_state.df is None:
#         st.warning("Upload and load a dataset from the Data tab to enable visualizations.")
#     else:
#         df = st.session_state.raw_df.copy()  # Work with raw data for accuracy
#         rules_df = st.session_state.rules_df if st.session_state.rules_df is not None else pd.DataFrame()
        
#         # ---------------------------------------------------------------------
#         # DEPARTMENT FILTER FOR VISUALIZATIONS
#         # ---------------------------------------------------------------------
#         if st.session_state.available_departments:
#             st.subheader("🔍 Filter by Department")
            
#             dept_options = ['All'] + st.session_state.available_departments
            
#             # MULTISELECT WIDGET
#             # CREATES: Dropdown with checkboxes for multiple selection
#             selected_viz_depts = st.multiselect(
#                 "Select departments to visualize",
#                 options=dept_options,
#                 default=['All'],
#                 key="viz_dept_filter"  # Unique key
#             )
            
#             # Filter dataframe based on selection
#             if 'All' in selected_viz_depts or not selected_viz_depts:
#                 df = st.session_state.raw_df.copy()  # Use all data
#             else:
#                 # Find department column
#                 dept_col = None
#                 for col in st.session_state.raw_df.columns:
#                     if col.lower().strip() in ['department', 'major', 'course']:
#                         dept_col = col
#                         break
                
#                 if dept_col:
#                     # Filter rows
#                     df = st.session_state.raw_df[
#                         st.session_state.raw_df[dept_col].astype(str).str.strip().isin(selected_viz_depts)
#                     ].copy()
#                 else:
#                     df = st.session_state.raw_df.copy()
        
#         # ---------------------------------------------------------------------
#         # VISUALIZATION SELECTOR
#         # ---------------------------------------------------------------------
#         # SELECTBOX WIDGET: Dropdown to choose which visualization to show
#         viz_choice = st.selectbox("Select visualization (or All)", [
#             "Final Grade Distribution (Pie)",
#             "Average Attendance by Group (Bar)",
#             "Final Score Distribution (Histogram)",
#             "Average Coursework by Department (Bar)",
#             "Attendance Category Distribution (Pie)",
#             "Rule Support vs Confidence (Scatter coloured by Lift)",
#             "Top Rules by Lift (List)",
#             "All Visuals (2x2 + extras)"
#         ], index=0)
        
#         # Descriptions for each visualization type
#         descriptions = {
#             "Final Grade Distribution (Pie)": "Proportion of students by final grade (A/B/C/D/F or dataset-specific labels).",
#             "Average Attendance by Group (Bar)": "Average attendance percentage grouped by department/major/course (auto-detected).",
#             "Final Score Distribution (Histogram)": "Distribution of numeric final scores across students.",
#             "Average Coursework by Department (Bar)": "Average coursework/assignment score per department/major (auto-detected).",
#             "Attendance Category Distribution (Pie)": "Counts of students in attendance tiers: Low/Medium/High/Excellent.",
#             "Rule Support vs Confidence (Scatter coloured by Lift)": "Each discovered rule plotted by support (x) and confidence (y); color/size = lift.",
#             "Top Rules by Lift (List)": "Readable list of top rules ordered by lift with the lift value beside each rule.",
#             "All Visuals (2x2 + extras)": "Shows four primary charts in a 2×2 grid, then two rule-based visuals below."
#         }
        
#         # Show description for selected visualization
#         st.caption(descriptions[viz_choice])
        
#         # ---------------------------------------------------------------------
#         # VISUALIZATION FUNCTIONS
#         # ---------------------------------------------------------------------
#         # Each function creates one specific chart type
        
#         def final_grade_pie():
#             """
#             PURPOSE: Show proportion of students in each grade category
#             CHART TYPE: Pie chart
#             USE CASE: Quick overview of grade distribution
#             """
#             # Try multiple possible column names
#             candidates = ["Final_Grade", "Final Grade", "FinalGrade", "GradeClass", "FinalGradePercent", "Grade"]
#             col = next((c for c in candidates if c in df.columns), None)
            
#             if col:
#                 # Count occurrences of each grade
#                 counts = df[col].astype(str).value_counts().reset_index()
#                 counts.columns = ["Grade", "Count"]
                
#                 # Create pie chart using Plotly Express
#                 fig = px.pie(
#                     counts, 
#                     names="Grade",   # Category labels
#                     values="Count",  # Slice sizes
#                     title="Final Grade Distribution"
#                 )
#                 fig.update_traces(textposition="inside", textinfo="percent+label")
                
#                 # Display chart
#                 st.plotly_chart(fig, use_container_width=True)
#                 st.caption("This pie chart shows how students are distributed across final-grade categories.")
                
#                 # Add export button
#                 export_plotly_png(fig, "final_grade_distribution.png")
#             else:
#                 st.info("No final-grade column found (e.g. 'Final_Grade' or 'Final Grade').")
        
#         # JUSTIFICATION for pie chart: Good for showing proportions of a whole
#         # WHAT IF REMOVED? Users can't see grade distribution overview
        
#         def avg_attendance_by_group_bar():
#             """
#             PURPOSE: Compare average attendance across departments
#             CHART TYPE: Bar chart
#             USE CASE: Identify departments with attendance issues
#             """
#             # Find grouping column
#             group_col = choose_group_column(df, ["Major", "Department", "Course1", "Course", "Program", "CourseName"])
#             if not group_col:
#                 st.info("No department/course column found.")
#                 return
            
#             # Find attendance column
#             att_candidates = ["Attendance", "Attendance (%)", "Attendance1"]
#             att_col = next((c for c in att_candidates if c in df.columns), None)
            
#             if not att_col:
#                 st.info("Attendance column missing.")
#                 return
            
#             # Calculate average attendance per group
#             tmp = df[[group_col, att_col]].dropna()
#             tmp[att_col] = pd.to_numeric(tmp[att_col], errors="coerce")
#             agg = tmp.groupby(group_col)[att_col].mean().reset_index().sort_values(att_col, ascending=False)
            
#             # Create bar chart
#             fig = px.bar(
#                 agg, 
#                 x=group_col, 
#                 y=att_col, 
#                 title=f"Average Attendance by {group_col}"
#             )
#             fig.update_layout(xaxis_tickangle=-45)  # Angle labels for readability
            
#             st.plotly_chart(fig, use_container_width=True)
#             st.caption(f"Shows average attendance per {group_col}.")
#             export_plotly_png(fig, "avg_attendance_by_group.png")
        
#         # JUSTIFICATION for bar chart: Good for comparing quantities across categories
        
#         def final_score_hist():
#             """
#             PURPOSE: Show distribution of final scores
#             CHART TYPE: Histogram
#             USE CASE: Identify if scores are normally distributed, skewed, or bimodal
#             """
#             candidates = ["Final_Score", "Final Score", "FinalScore", "TotalScore", "Total_Score"]
#             col = next((c for c in candidates if c in df.columns), None)
            
#             if not col:
#                 st.info("No numeric final-score column found.")
#                 return
            
#             # Create histogram
#             fig = px.histogram(
#                 df, 
#                 x=col, 
#                 nbins=20,  # Number of bins
#                 title="Final Score Distribution"
#             )
            
#             st.plotly_chart(fig, use_container_width=True)
#             st.caption("Shows how final scores are distributed (use to detect skew / outliers).")
#             export_plotly_png(fig, "final_score_distribution.png")
        
#         # JUSTIFICATION for histogram: Standard for showing continuous distributions
        
#         def avg_coursework_by_dept():
#             """
#             PURPOSE: Compare coursework performance across departments
#             CHART TYPE: Bar chart
#             USE CASE: Identify departments needing coursework support
#             """
#             cw_candidates = ["Coursework1", "Course work(1)%", "Coursework", "Assignments_Avg"]
#             cw_col = next((c for c in cw_candidates if c in df.columns), None)
#             group_col = choose_group_column(df, ["Major", "Department", "Course1", "Program", "Course"])
            
#             if not cw_col or not group_col:
#                 st.info("Missing coursework or grouping column.")
#                 return
            
#             # Calculate averages
#             tmp = df[[group_col, cw_col]].dropna()
#             tmp[cw_col] = pd.to_numeric(tmp[cw_col], errors="coerce")
#             agg = tmp.groupby(group_col)[cw_col].mean().reset_index().sort_values(cw_col, ascending=False)
#             agg.columns = [group_col, "AvgCoursework"]
            
#             # Create bar chart
#             fig = px.bar(
#                 agg, 
#                 x=group_col, 
#                 y="AvgCoursework", 
#                 title=f"Average Coursework ({cw_col}) by {group_col}"
#             )
#             fig.update_layout(xaxis_tickangle=-45, yaxis_title="Average Coursework Score")
            
#             st.plotly_chart(fig, use_container_width=True)
#             st.caption("Shows average coursework scores per department/course.")
#             export_plotly_png(fig, "avg_coursework_by_dept.png")
        
#         def attendance_category_pie():
#             """
#             PURPOSE: Show distribution of attendance tiers with ranges
#             CHART TYPE: Pie chart
#             USE CASE: Quick view of how many students in each attendance category
#             INNOVATION: Shows ranges directly in labels (Low (0-60%))
#             """
#             att_candidates = ["Attendance", "Attendance (%)", "Attendance1"]
#             att_col = next((c for c in att_candidates if c in df.columns), None)
            
#             if not att_col:
#                 st.info("Attendance column missing.")
#                 return
            
#             tmp = df.copy()
#             tmp["Attendance_num"] = pd.to_numeric(tmp[att_col], errors="coerce")
            
#             # Bin into categories WITH RANGES IN LABELS
#             tmp["Attendance_Category"] = pd.cut(
#                 tmp["Attendance_num"], 
#                 bins=[-1, 60, 80, 90, 100],
#                 labels=["Low (0-60%)", "Medium (61-80%)", "High (81-90%)", "Excellent (91-100%)"]
#             )
            
#             counts = tmp["Attendance_Category"].value_counts().reset_index()
#             counts.columns = ["Category", "Count"]
            
#             fig = px.pie(counts, names="Category", values="Count", title="Attendance Category Distribution")
#             st.plotly_chart(fig, use_container_width=True)
#             st.caption("Distribution of attendance tiers with percentage ranges shown in labels.")
#             export_plotly_png(fig, "attendance_category_distribution.png")
        
#         # KEY INNOVATION: Labels include ranges, making chart self-explanatory
        
#         def rules_support_confidence_scatter():
#             """
#             PURPOSE: Visualize rule quality metrics
#             CHART TYPE: Scatter plot
#             USE CASE: Identify high-confidence, high-support rules (top right)
#             """
#             if rules_df is None or rules_df.empty:
#                 st.info("No rules available. Run Apriori in the Association Rules tab.")
#                 return
            
#             if not {"support", "confidence"}.issubset(rules_df.columns):
#                 st.info("Rules missing support/confidence columns.")
#                 return
            
#             # Create scatter plot
#             fig = px.scatter(
#                 rules_df,
#                 x="support",        # X-axis: frequency
#                 y="confidence",     # Y-axis: reliability
#                 size="lift" if "lift" in rules_df.columns else None,  # Bubble size
#                 color="lift" if "lift" in rules_df.columns else None,  # Color
#                 hover_data=["antecedents", "consequents"],  # Show on hover
#                 title="Rules: Support vs Confidence (colour/size = lift)"
#             )
            
#             st.plotly_chart(fig, use_container_width=True)
#             st.caption("Each point is one rule. Higher lift suggests stronger-than-random association.")
#             export_plotly_png(fig, "rules_support_confidence.png")
        
#         # JUSTIFICATION: Scatter plot standard for showing relationship between 2 variables
#         # COLOR/SIZE by lift adds third dimension
        
#         def top_rules_by_lift_list(top_n=20):
#             """
#             PURPOSE: Show best rules in table format
#             CHART TYPE: Interactive table
#             USE CASE: Deep dive into top performing rules
#             """
#             if rules_df is None or rules_df.empty:
#                 st.info("No rules available.")
#                 return
            
#             # Sort by lift (or confidence if lift missing)
#             if "lift" in rules_df.columns:
#                 top = rules_df.sort_values("lift", ascending=False).head(top_n).reset_index(drop=True)
#             else:
#                 top = rules_df.sort_values("confidence", ascending=False).head(top_n).reset_index(drop=True)
            
#             # Prepare display columns
#             if "Readable_Explanation" in top.columns:
#                 display_col = "Readable_Explanation"
#             else:
#                 top["Readable_Explanation"] = top["antecedents"].astype(str) + " → " + top["consequents"].astype(str)
#                 display_col = "Readable_Explanation"
            
#             out = top[[display_col, "lift", "support", "confidence", "Num_Matching_Students"]].copy()
#             out.columns = ["Rule", "Lift", "Support", "Confidence", "Num_Matching_Students"]
            
#             st.markdown("**Top rules (ordered by Lift)**")
#             st.dataframe(out, width=1100, height=400)
#             st.caption("Listed rules ordered by lift (or confidence if lift missing).")
            
#             # Download button for CSV export
#             st.download_button(
#                 "Download Top Rules (CSV)", 
#                 out.to_csv(index=False).encode("utf-8"), 
#                 "top_rules_by_lift.csv"
#             )
        
#         # ---------------------------------------------------------------------
#         # VISUALIZATION DISPLAY LOGIC
#         # ---------------------------------------------------------------------
#         if viz_choice == "All Visuals (2x2 + extras)":
#             # Show multiple visualizations in grid layout
#             r1 = st.columns(2)  # First row: 2 columns
#             with r1[0]:
#                 final_grade_pie()
#             with r1[1]:
#                 avg_attendance_by_group_bar()
            
#             st.markdown("---")  # Horizontal line separator
            
#             r2 = st.columns(2)  # Second row: 2 columns
#             with r2[0]:
#                 final_score_hist()
#             with r2[1]:
#                 avg_coursework_by_dept()
            
#             st.markdown("## Rule-based visualizations")
#             rules_support_confidence_scatter()
#             st.markdown("---")
#             top_rules_by_lift_list(20)
        
#         else:
#             # Show single selected visualization
#             viz_map = {
#                 "Final Grade Distribution (Pie)": final_grade_pie,
#                 "Average Attendance by Group (Bar)": avg_attendance_by_group_bar,
#                 "Final Score Distribution (Histogram)": final_score_hist,
#                 "Average Coursework by Department (Bar)": avg_coursework_by_dept,
#                 "Attendance Category Distribution (Pie)": attendance_category_pie,
#                 "Rule Support vs Confidence (Scatter coloured by Lift)": rules_support_confidence_scatter,
#                 "Top Rules by Lift (List)": top_rules_by_lift_list
#             }
            
#             func = viz_map.get(viz_choice)
#             if func:
#                 if viz_choice == "Top Rules by Lift (List)":
#                     top_rules_by_lift_list(50)
#                 else:
#                     func()
#             else:
#                 st.info("Unknown visualization selected.")

# # UI-TO-CODE MAPPING FOR TAB 2:
# # - Department filter dropdown → st.multiselect()
# # - Visualization selector → st.selectbox()
# # - Charts → px.pie(), px.bar(), px.histogram(), px.scatter()
# # - Tables → st.dataframe()
# # - Download buttons → st.download_button()


# # =============================================================================
# # TAB 3: ASSOCIATION RULES
# # =============================================================================
# with tab_ar:
#     st.header("Association Rules - parameters & results")
    
#     if not st.session_state.data_loaded or st.session_state.df is None:
#         st.warning("Upload and load a dataset from the Data tab to enable Association Rules.")
#     else:
#         df = st.session_state.raw_df.copy()
        
#         # ---------------------------------------------------------------------
#         # DEPARTMENT FILTER FOR RULES
#         # ---------------------------------------------------------------------
#         st.subheader("🔍 Filter by Department")
        
#         if st.session_state.available_departments:
#             dept_options = ['All'] + st.session_state.available_departments
            
#             # MULTISELECT for department selection
#             selected_ar_depts = st.multiselect(
#                 "Select departments for association rule mining",
#                 options=dept_options,
#                 default=['All'],
#                 key="ar_dept_filter",
#                 help="Select one or more departments to analyze. 'All' will analyze the entire dataset."
#             )
            
#             if not selected_ar_depts:
#                 selected_ar_depts = ['All']  # Default if empty
#         else:
#             st.info("No departments found in dataset. Analyzing all data.")
#             selected_ar_depts = ['All']
        
#         # ---------------------------------------------------------------------
#         # APRIORI PARAMETERS
#         # ---------------------------------------------------------------------
#         st.subheader("Apriori parameters")
        
#         # SLIDER: Support threshold
#         support_val = st.slider(
#             "Min Support (for Apriori)", 
#             0.01, 1.0, 
#             float(st.session_state.last_support), 
#             0.01
#         )
        
#         # SLIDER: Confidence threshold
#         confidence_val = st.slider(
#             "Min Confidence (rule filter)", 
#             0.01, 1.0, 
#             float(st.session_state.last_confidence), 
#             0.01
#         )
        
#         # ---------------------------------------------------------------------
#         # RUN APRIORI BUTTON
#         # ---------------------------------------------------------------------
#         run_button = st.button("Run Apriori with these parameters")
        
#         if run_button:
#             # User clicked button - run analysis
#             with st.spinner("Running Apriori..."):  # Show loading spinner
#                 buf = StringIO()
#                 df.to_csv(buf, index=False)
#                 buf.seek(0)
                
#                 # Determine which departments to analyze
#                 depts_to_analyze = None if 'All' in selected_ar_depts else selected_ar_depts
                
#                 # Call backend pipeline
#                 rules_df = run_apriori_pipeline(
#                     buf, 
#                     min_support=support_val, 
#                     min_confidence=confidence_val,
#                     selected_departments=depts_to_analyze
#                 )
                
#                 # Store results
#                 st.session_state.rules_df = rules_df if rules_df is not None else pd.DataFrame()
#                 st.session_state.last_support = support_val
#                 st.session_state.last_confidence = confidence_val
#                 st.session_state.selected_departments = selected_ar_depts
                
#                 if rules_df is not None and not rules_df.empty:
#                     dept_msg = f"for {', '.join(selected_ar_depts)}" if 'All' not in selected_ar_depts else "for all departments"
#                     st.success(f"Apriori completed {dept_msg}. Found {len(rules_df)} rules.")
#                 else:
#                     st.warning("No rules found. Try lowering support/confidence thresholds.")
        
#         else:
#             # Button not clicked - use previous results
#             rules_df = st.session_state.rules_df if st.session_state.rules_df is not None else pd.DataFrame()
#             dept_info = ', '.join(st.session_state.selected_departments) if st.session_state.selected_departments else 'All'
#             st.info(f"Using previously generated rules (support={st.session_state.last_support}, confidence={st.session_state.last_confidence}, departments={dept_info}).")
        
#         # ---------------------------------------------------------------------
#         # DISPLAY RULES
#         # ---------------------------------------------------------------------
#         if rules_df is None or rules_df.empty:
#             st.info("No association rules found for the current parameters. Try lowering support/confidence.")
#         else:
#             # Sort by lift (or confidence if lift missing)
#             if "lift" in rules_df.columns:
#                 display_df = rules_df.sort_values("lift", ascending=False).reset_index(drop=True)
#             else:
#                 display_df = rules_df.sort_values("confidence", ascending=False).reset_index(drop=True)
            
#             # Select columns to display
#             cols_to_show = [
#                 "Readable_Explanation", "antecedents", "consequents", 
#                 "support", "confidence", "lift", "Risk_Level", 
#                 "Recommendation", "Num_Matching_Students"
#             ]
#             available = [c for c in cols_to_show if c in display_df.columns]
            
#             st.write(f"Showing all rules ordered by {'lift' if 'lift' in display_df.columns else 'confidence'} (total: {len(display_df)})")
            
#             # Display rules table
#             st.dataframe(display_df[available], height=600)
            
#             # Optional: Show matching student IDs
#             if st.checkbox("Show Matching Student IDs for all rules"):
#                 if "Matching_Student_IDs" in display_df.columns:
#                     st.dataframe(
#                         display_df[["Readable_Explanation", "Matching_Student_IDs"]], 
#                         height=400
#                     )
#                 else:
#                     st.info("Matching student IDs not available in rules.")
            
#             # Download button
#             st.download_button(
#                 "💾 Download All Rules (.csv)", 
#                 display_df.to_csv(index=False).encode("utf-8"), 
#                 "all_rules.csv"
#             )

# UI-TO-CODE MAPPING FOR TAB 3:
# - Department multiselect → st.multiselect()
# - Support slider → st.slider()
# - Confidence slider → st.slider()
# - "Run Apriori" button → st.button()
# - Loading spinner → st.spinner()
# - Rules table → st.dataframe()
# - Checkbox → st.checkbox()
# - Download button → st.download_button()


# =============================================================================
# END OF STUDENT_WEB_APP.PY
# =============================================================================

# OVERALL IMPACT ANALYSIS:
# 
# IF ENTIRE FILE REMOVED: No user interface, backend unusable
# IMPACT: CRITICAL
#
# KEY COMPONENTS:
# 1. Streamlit framework - Rapid UI development
# 2. Session state - Persistent data across reruns
# 3. Three-tab layout - Organized workflow
# 4. File uploader - Data input
# 5. Department filter - Key innovation
# 6. Interactive visualizations - Data exploration
# 7. Parameter controls - Experimentation
# 8. Results display - Actionable output
#
# JUSTIFICATIONS:
# - Streamlit chosen for speed and ease of development
# - Tabs chosen for logical workflow and reduced cognitive load
# - Plotly chosen for interactive, professional charts
# - Session state essential for Streamlit reactivity
# - Department filter enables targeted analysis (innovation)
# - Readable ranges in charts (innovation)
# - Download buttons for report integration
#
# ALTERNATIVES CONSIDERED:
# - Flask: Too much boilerplate code
# - Django: Overkill for this application
# - Dash: Similar to Streamlit but more verbose
# - Pure HTML/JS: Would require separate frontend/backend
#
# CONCLUSION: Streamlit optimal choice for data science web apps
#             Balance of simplicity and functionality






























































# # student_web_app.py
# import streamlit as st
# import pandas as pd
# from io import StringIO
# import plotly.express as px
# from rules_backend import run_apriori_pipeline, get_limitations, calculate_linear_regression

# # Page settings
# st.set_page_config(page_title="🎓 Student Monitoring Dashboard", layout="wide")
# st.title("🎓 Student Performance Monitoring & Prediction System")

# # ---------------- Sidebar: global params & limitations ----------------
# st.sidebar.header("⚙️ Analysis Parameters")
# # These are default values shown before AR tab explicitly re-runs pipeline
# default_support = 0.15
# default_confidence = 0.6
# min_support = st.sidebar.slider("Default Minimum Support", 0.01, 1.0, default_support, 0.01)
# min_confidence = st.sidebar.slider("Default Minimum Confidence", 0.01, 1.0, default_confidence, 0.01)

# with st.sidebar.expander("⚠️ System Limitations"):
#     for lim in get_limitations():
#         st.write("• " + lim)

# # Rule display filters (persist across tabs)
# st.sidebar.header("🔍 Rule Display Filters")
# display_min_conf = st.sidebar.slider("Display Min Confidence", 0.0, 1.0, 0.6, 0.05)
# display_min_supp = st.sidebar.slider("Display Min Support", 0.0, 1.0, 0.1, 0.05)
# selected_risks = st.sidebar.multiselect(
#     "Risk Levels to show (Rules)",
#     ["At Risk", "Stable", "Excellent", "Unknown"],
#     default=["At Risk", "Stable", "Excellent"]
# )

# # ---------------- Session state init ----------------
# if "df" not in st.session_state:
#     st.session_state.df = None
# if "rules_df" not in st.session_state:
#     st.session_state.rules_df = None
# if "data_loaded" not in st.session_state:
#     st.session_state.data_loaded = False
# if "last_support" not in st.session_state:
#     st.session_state.last_support = min_support
# if "last_confidence" not in st.session_state:
#     st.session_state.last_confidence = min_confidence

# # ---------------- Utility functions ----------------
# def export_plotly_png(fig, filename="chart.png"):
#     try:
#         img_bytes = fig.to_image(format="png")
#         st.download_button("📥 Export chart as PNG", data=img_bytes, file_name=filename, mime="image/png")
#     except Exception:
#         st.warning("Export requires 'kaleido'. Install: pip install kaleido")

# def choose_group_column(df, candidates):
#     """Return first available column in candidates present in df, else None."""
#     for c in candidates:
#         if c in df.columns:
#             return c
#     return None

# # ---------------- Tabs: Data | Visuals | Association Rules ----------------
# tab_data, tab_visuals, tab_ar = st.tabs(["📁 Data", "📈 Visuals", "📋 Association Rules"])

# # ---------------- TAB 1: Data (default) ----------------
# with tab_data:
#     st.header("Upload and preview dataset")
#     st.write("Upload a CSV file containing student performance data. After uploading press **Load dataset** to prepare data for analysis.")
#     col1, col2 = st.columns([2,1])
#     with col1:
#         uploaded_file = st.file_uploader("Choose CSV file", type=["csv"])
#     with col2:
#         dataset_label = st.text_input("Dataset label / description (optional)", key="dataset_label")
#     # Show example / instructions collapsible
#     with st.expander("Expected columns (examples) - click to expand"):
#         st.markdown("""
#         **Recommended column names** (the app maps common variants):
#         - StudentID / Student_ID
#         - Major / Department / Course1
#         - Attendance / Attendance1
#         - Course work(1)% / Coursework1
#         - Exam(1) / Exam1
#         - Final_Score / Final Grade / Final_Grade
#         - Absences, GPA, HasTutor, Extracurricular
#         """)
#     if uploaded_file is not None:
#         st.success("File uploaded — click **Load dataset** to parse and run Apriori (first run might take a few seconds).")
#         if st.button("Load dataset"):
#             try:
#                 # read into dataframe and store in session
#                 df = pd.read_csv(uploaded_file)
#                 # basic cleaning: strip column names
#                 df.columns = [c.strip() for c in df.columns]
#                 # store
#                 st.session_state.df = df
#                 st.session_state.data_loaded = True
#                 # run Apriori pipeline once and store rules (use defaults)
#                 buf = StringIO()
#                 df.to_csv(buf, index=False)
#                 buf.seek(0)
#                 rules_df = run_apriori_pipeline(buf, min_support=min_support, min_confidence=min_confidence)
#                 st.session_state.rules_df = rules_df if rules_df is not None else pd.DataFrame()
#                 st.session_state.last_support = min_support
#                 st.session_state.last_confidence = min_confidence
#                 st.success("Dataset loaded and Apriori executed (defaults used).")
#             except Exception as e:
#                 st.error("Failed to load dataset: " + str(e))
#                 st.session_state.data_loaded = False
#     else:
#         st.info("No file selected yet. Use the Browse button above to select a CSV file from your device.")

#     # Show dataset in smaller scrollable window when loaded
#     if st.session_state.data_loaded and st.session_state.df is not None:
#         st.markdown("**Dataset preview**")
#         st.dataframe(st.session_state.df.head(200), height=300)


#         # ---------------- TAB 2: Visuals ----------------
# with tab_visuals:
#     st.header("Visualizations")
#     if not st.session_state.data_loaded or st.session_state.df is None:
#         st.warning("Upload and load a dataset from the Data tab to enable visualizations.")
#     else:
#         df = st.session_state.df.copy()
#         rules_df = st.session_state.rules_df if st.session_state.rules_df is not None else pd.DataFrame()

#         # Selection dropdown
#         viz_choice = st.selectbox("Select visualization (or All)", [
#             "Final Grade Distribution (Pie)",
#             "Average Attendance by Group (Bar)",
#             "Final Score Distribution (Histogram)",
#             "Average Coursework by Department (Bar)",
#             "Attendance Category Distribution (Pie)",
#             "Rule Support vs Confidence (Scatter coloured by Lift)",
#             "Top Rules by Lift (List)",
#             "All Visuals (2x2 + extras)"
#         ], index=0)

#         # short descriptions
#         descriptions = {
#             "Final Grade Distribution (Pie)": "Proportion of students by final grade (A/B/C/D/F or whatever labels you have).",
#             "Average Attendance by Group (Bar)": "Average attendance percentage grouped by department/major/course (auto-detected).",
#             "Final Score Distribution (Histogram)": "Distribution of numeric final scores across students.",
#             "Average Coursework by Department (Bar)": "Average coursework/assignment score per department/major (auto-detected).",
#             "Attendance Category Distribution (Pie)": "Counts of students in attendance tiers: Low/Medium/High/Excellent.",
#             "Rule Support vs Confidence (Scatter coloured by Lift)": "Each discovered rule plotted by support (x) and confidence (y); color/size = lift.",
#             "Top Rules by Lift (List)": "Readable list of top rules ordered by lift with the lift value beside each rule.",
#             "All Visuals (2x2 + extras)": "Shows the four main distribution charts in a 2×2 grid, then shows two additional rule visuals below."
#         }
#         st.caption(descriptions[viz_choice])

#         # ---- chart functions ----
#         def final_grade_pie():
#             # Accept multiple possible final grade column names
#             candidates = ["Final_Grade", "Final Grade", "FinalGrade", "GradeClass", "FinalGradePercent"]
#             col = next((c for c in candidates if c in df.columns), None)
#             if col:
#                 counts = df[col].astype(str).value_counts().reset_index()
#                 counts.columns = ["Grade", "Count"]
#                 fig = px.pie(counts, names="Grade", values="Count", title="Final Grade Distribution")
#                 fig.update_traces(textposition="inside", textinfo="percent+label")
#                 st.plotly_chart(fig, use_container_width=True)
#                 st.caption("This pie chart shows how students are distributed across final-grade categories.")
#                 export_plotly_png(fig, "final_grade_distribution.png")
#             else:
#                 st.info("No final-grade column found (e.g. 'Final_Grade' or 'Final Grade').")

#         def avg_attendance_by_group_bar():
#             group_col = choose_group_column(df, ["Major", "Department", "Course1", "Course", "Program", "CourseName"])
#             if not group_col:
#                 st.info("No department/course column found. Expected 'Major' or 'Department' or 'Course1'.")
#                 return
#             if "Attendance" not in df.columns:
#                 st.info("Attendance column missing.")
#                 return
#             tmp = df[[group_col, "Attendance"]].dropna()
#             tmp["Attendance"] = pd.to_numeric(tmp["Attendance"], errors="coerce")
#             agg = tmp.groupby(group_col)["Attendance"].mean().reset_index().sort_values("Attendance", ascending=False)
#             fig = px.bar(agg, x=group_col, y="Attendance", title=f"Average Attendance by {group_col}")
#             fig.update_layout(xaxis_tickangle=-45)
#             st.plotly_chart(fig, use_container_width=True)
#             st.caption(f"Shows average attendance per {group_col}.")
#             export_plotly_png(fig, "avg_attendance_by_group.png")

#         def final_score_hist():
#             candidates = ["Final_Score", "Final Score", "FinalScore", "TotalScore"]
#             col = next((c for c in candidates if c in df.columns), None)
#             if not col:
#                 st.info("No numeric final-score column found (e.g. 'Final_Score').")
#                 return
#             fig = px.histogram(df, x=col, nbins=20, title="Final Score Distribution")
#             st.plotly_chart(fig, use_container_width=True)
#             st.caption("Shows how final scores are distributed (use to detect skew / outliers).")
#             export_plotly_png(fig, "final_score_distribution.png")

#         def avg_coursework_by_dept():
#             # new chart requested: average coursework by department
#             # detect coursework columns and group column
#             cw_candidates = ["Coursework1", "Course work(1)%", "Coursework", "Assignments_Avg"]
#             cw_col = next((c for c in cw_candidates if c in df.columns), None)
#             group_col = choose_group_column(df, ["Major", "Department", "Course1", "Program", "Course"])
#             if not cw_col:
#                 st.info("No coursework column found (e.g. 'Coursework1' or 'Course work(1)%').")
#                 return
#             if not group_col:
#                 st.info("No department/course column found to group by.")
#                 return
#             tmp = df[[group_col, cw_col]].dropna()
#             tmp[cw_col] = pd.to_numeric(tmp[cw_col], errors="coerce")
#             agg = tmp.groupby(group_col)[cw_col].mean().reset_index().sort_values(cw_col, ascending=False)
#             agg.columns = [group_col, "AvgCoursework"]
#             fig = px.bar(agg, x=group_col, y="AvgCoursework", title=f"Average Coursework ({cw_col}) by {group_col}")
#             fig.update_layout(xaxis_tickangle=-45, yaxis_title="Average Coursework Score")
#             st.plotly_chart(fig, use_container_width=True)
#             st.caption("Shows average coursework scores per department/course. Useful to compare assignment performance across groups.")
#             export_plotly_png(fig, "avg_coursework_by_dept.png")

#         def attendance_category_pie():
#             if "Attendance" not in df.columns:
#                 st.info("Attendance column missing.")
#                 return
#             tmp = df.copy()
#             tmp["Attendance_num"] = pd.to_numeric(tmp["Attendance"], errors="coerce")
#             tmp["Attendance_Category"] = pd.cut(tmp["Attendance_num"], bins=[-1, 60, 80, 90, 100],
#                                                labels=["Low", "Medium", "High", "Excellent"])
#             counts = tmp["Attendance_Category"].value_counts().reset_index()
#             counts.columns = ["Category", "Count"]
#             fig = px.pie(counts, names="Category", values="Count", title="Attendance Category Distribution")
#             st.plotly_chart(fig, use_container_width=True)
#             st.caption("Distribution of attendance tiers derived from numeric attendance values.")
#             export_plotly_png(fig, "attendance_category_distribution.png")

#         def rules_support_confidence_scatter():
#             if rules_df is None or rules_df.empty:
#                 st.info("No rules available. Run Apriori in the Association Rules tab or load dataset again.")
#                 return
#             if not {"support", "confidence"}.issubset(rules_df.columns):
#                 st.info("Rules do not have 'support' and 'confidence' fields.")
#                 return
#             fig = px.scatter(
#                 rules_df,
#                 x="support",
#                 y="confidence",
#                 size="lift" if "lift" in rules_df.columns else None,
#                 color="lift" if "lift" in rules_df.columns else None,
#                 hover_data=["antecedents", "consequents"],
#                 title="Rules: Support vs Confidence (colour/size = lift)"
#             )
#             st.plotly_chart(fig, use_container_width=True)
#             st.caption("Each point is one discovered rule. Higher lift suggests stronger-than-random association.")
#             export_plotly_png(fig, "rules_support_confidence.png")

#         def top_rules_by_lift_list(top_n=20):
#             if rules_df is None or rules_df.empty or "lift" not in rules_df.columns:
#                 st.info("No rules with 'lift' available.")
#                 return
#             top = rules_df.sort_values("lift", ascending=False).head(top_n).reset_index(drop=True)
#             # Ensure readable rule column
#             if "Readable_Explanation" in top.columns:
#                 display_col = "Readable_Explanation"
#             else:
#                 # fallback: combine antecedents & consequents
#                 top["Readable_Explanation"] = top["antecedents"].astype(str) + " → " + top["consequents"].astype(str)
#                 display_col = "Readable_Explanation"
#             # show as a clean table: Rule | Lift | Support | Confidence | Num matched
#             out = top[[display_col, "lift", "support", "confidence", "Num_Matching_Students"]].copy()
#             out.columns = ["Rule", "Lift", "Support", "Confidence", "Num_Matching_Students"]
#             st.markdown("**Top rules by Lift (highest first)**")
#             st.dataframe(out, width=1100, height=350)
#             st.caption("Listed rules are ordered by lift. Use filters in the Association Rules tab to refine which rules are generated.")
#             # Provide csv export
#             st.download_button("Download Top Rules (CSV)", out.to_csv(index=False).encode("utf-8"), "top_rules_by_lift.csv")

#         # ---- Decision logic: 2x2 grid for main visuals, extras below ----
#         if viz_choice == "All Visuals (2x2 + extras)":
#             # 2x2 grid: choose four primary visuals (final grade, avg attendance by group, final score hist, avg coursework)
#             r1 = st.columns(2)
#             with r1[0]:
#                 final_grade_pie()
#             with r1[1]:
#                 avg_attendance_by_group_bar()
#             st.markdown("---")
#             r2 = st.columns(2)
#             with r2[0]:
#                 final_score_hist()
#             with r2[1]:
#                 avg_coursework_by_dept()
#             st.markdown("## Rule-based visualizations")
#             rules_support_confidence_scatter()
#             st.markdown("---")
#             top_rules_by_lift_list(20)

#         else:
#             # Map selection to functions
#             viz_map = {
#                 "Final Grade Distribution (Pie)": final_grade_pie,
#                 "Average Attendance by Group (Bar)": avg_attendance_by_group_bar,
#                 "Final Score Distribution (Histogram)": final_score_hist,
#                 "Average Coursework by Department (Bar)": avg_coursework_by_dept,
#                 "Attendance Category Distribution (Pie)": attendance_category_pie,
#                 "Rule Support vs Confidence (Scatter coloured by Lift)": rules_support_confidence_scatter,
#                 "Top Rules by Lift (List)": top_rules_by_lift_list
#             }
#             func = viz_map.get(viz_choice)
#             if func:
#                 # if top_rules_by_lift_list expects param, handle separately
#                 if viz_choice == "Top Rules by Lift (List)":
#                     top_rules_by_lift_list(50)
#                 else:
#                     func()
#             else:
#                 st.info("Unknown visualization selected.")


# # # ---------------- TAB 2: Visuals ----------------
# # with tab_visuals:
# #     st.header("Visualizations")
# #     if not st.session_state.data_loaded or st.session_state.df is None:
# #         st.warning("Upload and load a dataset from the Data tab to enable visualizations.")
# #     else:
# #         df = st.session_state.df.copy()
# #         rules_df = st.session_state.rules_df if st.session_state.rules_df is not None else pd.DataFrame()

# #         # Visual selection (single or all)
# #         viz_choice = st.selectbox("Select visualization (or All)", [
# #             "Final Grade Distribution (Pie)",
# #             "Average Attendance by Group (Bar)",
# #             "Final Score Distribution (Histogram)",
# #             "Rule Support vs Confidence (Scatter coloured by Lift)",
# #             "Top Rules by Lift (Bar)",
# #             "Attendance Category Distribution (Pie)",
# #             "All Visuals (side-by-side)"
# #         ], index=0)

# #         # description area
# #         descriptions = {
# #             "Final Grade Distribution (Pie)": "Shows the proportion of students by final grade (A/B/C/D/F).",
# #             "Average Attendance by Group (Bar)": "Average attendance by department/course/major (auto-detected).",
# #             "Final Score Distribution (Histogram)": "Distribution of numeric final scores.",
# #             "Rule Support vs Confidence (Scatter coloured by Lift)": "Scatter of rules by support & confidence (colour=lift).",
# #             "Top Rules by Lift (Bar)": "Top rules by lift metric (strong associations).",
# #             "Attendance Category Distribution (Pie)": "Counts of attendance categories (Low/Medium/High/Excellent).",
# #             "All Visuals (side-by-side)": "Show all visuals in a 2x3 grid."
# #         }
# #         st.caption(descriptions[viz_choice])

# #         # ---- helper visualization functions ----
# #         def final_grade_pie():
# #             if any(c in df.columns for c in ["Final_Grade", "Final Grade", "FinalGrade", "GradeClass"]):
# #                 col_names = ["Final_Grade", "Final Grade", "FinalGrade", "GradeClass"]
# #                 col = next((c for c in col_names if c in df.columns), None)
# #                 counts = df[col].astype(str).value_counts().reset_index()
# #                 counts.columns = ["Grade", "Count"]
# #                 fig = px.pie(counts, names="Grade", values="Count", title="Final Grade Distribution")
# #                 st.plotly_chart(fig, use_container_width=True)
# #                 export_plotly_png(fig, "final_grade_distribution.png")
# #             else:
# #                 st.info("No final grade column found. Expected e.g. 'Final_Grade' or 'Final Grade'.")

# #         def avg_attendance_by_group_bar():
# #             # choose grouping column intelligently to avoid using grade letters
# #             group_candidates = ["Major", "Department", "Course1", "Course", "CourseName"]
# #             group_col = choose_group_column(df, group_candidates)
# #             if group_col is None:
# #                 st.info("No department/course column found (Major/Department/Course1).")
# #                 return
# #             if "Attendance" not in df.columns:
# #                 st.info("Attendance column missing.")
# #                 return
# #             tmp = df[[group_col, "Attendance"]].dropna()
# #             # convert numeric attendance if needed
# #             tmp["Attendance"] = pd.to_numeric(tmp["Attendance"], errors="coerce")
# #             agg = tmp.groupby(group_col)["Attendance"].mean().reset_index().sort_values("Attendance", ascending=False)
# #             fig = px.bar(agg, x=group_col, y="Attendance", title=f"Average Attendance by {group_col}")
# #             fig.update_layout(xaxis_tickangle=-45)
# #             st.plotly_chart(fig, use_container_width=True)
# #             export_plotly_png(fig, "avg_attendance_by_group.png")

# #         def final_score_hist():
# #             col_candidates = ["Final_Score", "Final Score", "FinalScore"]
# #             col = next((c for c in col_candidates if c in df.columns), None)
# #             if col is None:
# #                 st.info("No numeric final score column found (e.g. 'Final_Score').")
# #                 return
# #             fig = px.histogram(df, x=col, nbins=20, title="Final Score Distribution")
# #             st.plotly_chart(fig, use_container_width=True)
# #             export_plotly_png(fig, "final_score_hist.png")

# #         def rules_support_confidence_scatter():
# #             if rules_df is None or rules_df.empty:
# #                 st.info("No rules available. Generate rules in Association Rules tab (or lower thresholds).")
# #                 return
# #             if not {"support", "confidence"}.issubset(rules_df.columns):
# #                 st.info("Rules do not have 'support' and 'confidence' columns.")
# #                 return
# #             fig = px.scatter(rules_df, x="support", y="confidence",
# #                              color="lift" if "lift" in rules_df.columns else None,
# #                              size="lift" if "lift" in rules_df.columns else None,
# #                              hover_data=["antecedents", "consequents"],
# #                              title="Rules: Support vs Confidence (colour=size → lift)")
# #             st.plotly_chart(fig, use_container_width=True)
# #             export_plotly_png(fig, "rules_support_confidence.png")

# #         def top_rules_by_lift_bar():
# #             if rules_df is None or rules_df.empty or "lift" not in rules_df.columns:
# #                 st.info("No rules with 'lift' available.")
# #                 return
# #             top = rules_df.sort_values("lift", ascending=False).head(12).reset_index(drop=True)
# #             top["label"] = top.index.map(lambda i: f"R{i+1}") + ": " + top["antecedents"].str.slice(0, 60)
# #             fig = px.bar(top, x="label", y="lift",
# #                          hover_data=["antecedents", "consequents", "support", "confidence"],
# #                          title="Top Rules by Lift")
# #             fig.update_layout(xaxis_tickangle=-45)
# #             st.plotly_chart(fig, use_container_width=True)
# #             export_plotly_png(fig, "top_rules_by_lift.png")

# #         def attendance_category_pie():
# #             if "Attendance" not in df.columns:
# #                 st.info("Attendance column missing.")
# #                 return
# #             tmp = df.copy()
# #             tmp["Attendance_num"] = pd.to_numeric(tmp["Attendance"], errors="coerce")
# #             tmp["Attendance_Category"] = pd.cut(tmp["Attendance_num"], bins=[-1,60,80,90,100],
# #                                                labels=["Low", "Medium", "High", "Excellent"])
# #             counts = tmp["Attendance_Category"].value_counts().reset_index()
# #             counts.columns = ["Category", "Count"]
# #             fig = px.pie(counts, names="Category", values="Count", title="Attendance Category Distribution")
# #             st.plotly_chart(fig, use_container_width=True)
# #             export_plotly_png(fig, "attendance_category_pie.png")

# #         # ---- Display either single or all in grid ----
# #         if viz_choice == "All Visuals (side-by-side)":
# #             # two rows of three columns
# #             row1 = st.columns(3)
# #             with row1[0]:
# #                 final_grade_pie()
# #             with row1[1]:
# #                 avg_attendance_by_group_bar()
# #             with row1[2]:
# #                 final_score_hist()
# #             st.markdown("---")
# #             row2 = st.columns(3)
# #             with row2[0]:
# #                 rules_support_confidence_scatter()
# #             with row2[1]:
# #                 top_rules_by_lift_bar()
# #             with row2[2]:
# #                 attendance_category_pie()
# #         else:
# #             # map selection to functions
# #             viz_map = {
# #                 "Final Grade Distribution (Pie)": final_grade_pie,
# #                 "Average Attendance by Group (Bar)": avg_attendance_by_group_bar,
# #                 "Final Score Distribution (Histogram)": final_score_hist,
# #                 "Rule Support vs Confidence (Scatter coloured by Lift)": rules_support_confidence_scatter,
# #                 "Top Rules by Lift (Bar)": top_rules_by_lift_bar,
# #                 "Attendance Category Distribution (Pie)": attendance_category_pie
# #             }
# #             func = viz_map.get(viz_choice)
# #             if func:
# #                 func()
# #             else:
# #                 st.info("Unknown visualization selected.")

# # ---------------- TAB 3: Association Rules (parameters + display) ----------------
# with tab_ar:
#     st.header("Association Rules - parameters & results")
#     if not st.session_state.data_loaded or st.session_state.df is None:
#         st.warning("Upload and load a dataset from the Data tab to enable Association Rules.")
#     else:
#         df = st.session_state.df.copy()
#         # AR control panel: allow re-running with different thresholds
#         st.subheader("Apriori parameters")
#         support_val = st.slider("Min Support (for Apriori)", 0.01, 1.0, float(st.session_state.last_support), 0.01)
#         confidence_val = st.slider("Min Confidence (rule filter)", 0.01, 1.0, float(st.session_state.last_confidence), 0.01)
#         run_button = st.button("Run Apriori with these parameters")

#         if run_button or st.session_state.rules_df is None:
#             # run and store rules
#             with st.spinner("Running Apriori..."):
#                 buf = StringIO()
#                 df.to_csv(buf, index=False)
#                 buf.seek(0)
#                 rules_df = run_apriori_pipeline(buf, min_support=support_val, min_confidence=confidence_val)
#                 st.session_state.rules_df = rules_df if rules_df is not None else pd.DataFrame()
#                 st.session_state.last_support = support_val
#                 st.session_state.last_confidence = confidence_val
#             st.success("Apriori completed.")
#         else:
#             rules_df = st.session_state.rules_df if st.session_state.rules_df is not None else pd.DataFrame()
#             st.info(f"Using previously generated rules (support={st.session_state.last_support}, confidence={st.session_state.last_confidence}).")

#         # Display rules with filters
#         if rules_df is None or rules_df.empty:
#             st.info("No association rules found for the current parameters. Try lowering support/confidence.")
#         else:
#             # Apply display filters from sidebar
#             filtered = rules_df[
#                 (rules_df["confidence"] >= display_min_conf) &
#                 (rules_df["support"] >= display_min_supp) &
#                 (rules_df["Risk_Level"].isin(selected_risks))
#             ]
#             st.write(f"Showing {len(filtered)} of {len(rules_df)} rules after display filters.")
#             st.dataframe(filtered[["Readable_Explanation", "antecedents", "consequents", "support", "confidence", "lift", "Risk_Level", "Recommendation", "Num_Matching_Students"]], height=450)
#             if st.checkbox("Show Matching Student IDs for filtered rules"):
#                 st.dataframe(filtered[["Readable_Explanation", "Matching_Student_IDs"]], height=300)
#             st.download_button("💾 Download filtered rules (.csv)", filtered.to_csv(index=False).encode("utf-8"), "filtered_rules.csv")






















































# # student_web_app.py
# import streamlit as st
# import pandas as pd
# from rules_backend import run_apriori_pipeline
# import plotly.graph_objects as go

# # Page config
# st.set_page_config(page_title="🎓 Student Monitoring Dashboard", layout="wide")
# st.title("🎓 Student Performance Monitoring & Prediction System")

# # Sidebar
# st.sidebar.header("⚙️ Analysis Parameters")
# min_support = st.sidebar.slider("Minimum Support", 0.05, 1.0, 0.15, 0.01)
# min_confidence = st.sidebar.slider("Minimum Confidence", 0.1, 1.0, 0.6, 0.05)

# # File uploader
# uploaded_file = st.file_uploader("📂 Upload a student data CSV file", type=["csv"])

# if uploaded_file is not None:
#     try:
#         # Peek at first few rows to detect dataset type
#         df_temp = pd.read_csv(uploaded_file, nrows=1)
#         uploaded_file.seek(0)  # Reset for full read later

#         # Show dataset info
#         if 'Student ID' in df_temp.columns and 'Attendance1' in df_temp.columns:
#             st.info("📊 Dataset Detected: Custom Academic Dataset")
#         elif 'G1' in df_temp.columns and 'G3' in df_temp.columns:
#             st.info("📊 Dataset Detected: UCI Student-Por (Alcohol & Grades)")
#         else:
#             st.info("📊 Dataset Uploaded – Processing...")

#         with st.spinner("🔍 Running Apriori analysis..."):
#             rules_df = run_apriori_pipeline(uploaded_file, min_support=min_support, min_confidence=min_confidence)

#         st.success("✅ Rule generation complete!")

#         # === DASHBOARD SUMMARY CARDS ===
#         st.subheader("📊 Dashboard Overview")

#         total_students = rules_df['Matching_Student_IDs'].explode().nunique()
#         total_rules = len(rules_df)
#         at_risk_count = len(rules_df[rules_df['Prediction_Label'] == 'At Risk'])
#         percent_at_risk = (at_risk_count / total_rules * 100) if total_rules > 0 else 0

#         col1, col2, col3 = st.columns(3)
#         col1.metric("👥 Total Students Analyzed", total_students)
#         col2.metric("📋 Total Rules Generated", total_rules)
#         col3.metric("⚠️ % Rules Indicating Risk", f"{percent_at_risk:.1f}%")

#         st.markdown("---")

#         # === TABS ===
#         tab1, tab2, tab3 = st.tabs(["📋 Rules", "📈 Visualizations", "📤 Reports"])

#         with tab1:
#             st.subheader("Generated Association Rules")
#             st.dataframe(rules_df[[
#                 'Readable_Explanation', 'support', 'confidence',
#                 'Prediction_Label', 'Recommendation'
#             ]], use_container_width=True)

#             if st.checkbox(">Show matching student IDs"):
#                 st.dataframe(rules_df[['Readable_Explanation', 'Matching_Student_IDs']],
#                             use_container_width=True)

#             csv_full = rules_df.to_csv(index=False).encode("utf-8")
#             st.download_button("💾 Download All Rules as CSV", data=csv_full,
#                                file_name="all_generated_rules.csv", mime="text/csv")

#         with tab2:
#             st.subheader("Interactive Charts")
#             st.markdown("### 🔗 Pattern Flow: Antecedents to Consequents (Sankey)")

#             top_rules = rules_df.nlargest(20, 'confidence')
#             sources = [r['antecedents'] for _, r in top_rules.iterrows()]
#             targets = [r['consequents'] for _, r in top_rules.iterrows()]
#             values = [r['confidence'] for _, r in top_rules.iterrows()]

#             labels = list(set(sources + targets))
#             source_idx = [labels.index(s) for s in sources]
#             target_idx = [labels.index(t) for t in targets]

#             fig = go.Figure(data=[go.Sankey(
#                 node=dict(label=labels, color="steelblue"),
#                 link=dict(source=source_idx, target=target_idx, value=values, color="rgba(135,206,250,0.4)")
#             )])
#             fig.update_layout(title="Top High-Confidence Patterns", font_size=12)
#             st.plotly_chart(fig, use_container_width=True)

#         with tab3:
#             st.subheader("📥 At-Risk Student Report")
#             at_risk_rules = rules_df[rules_df['Prediction_Label'] == 'At Risk']
#             at_risk_students = at_risk_rules['Matching_Student_IDs'].explode().dropna().unique()
#             st.info(f"⚠️ Found **{len(at_risk_students)} students** flagged as 'At Risk'.")

#             if len(at_risk_students) > 0:
#                 df_risk = pd.DataFrame({'Student ID': at_risk_students})
#                 st.dataframe(df_risk, use_container_width=True)
#                 csv_risk = df_risk.to_csv(index=False).encode("utf-8")
#                 st.download_button("⬇️ Download At-Risk Students", data=csv_risk,
#                                    file_name="at_risk_students.csv", mime="text/csv")

#     except Exception as e:
#         st.error(f"❌ An error occurred: {e}")
# else:
#     st.info("👆 Upload a CSV file to begin analysis.")









































