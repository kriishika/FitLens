# ==================================================================
# Purpose:      Project on obesity by Team 4
# Author:       Krishika, Jon, XinYi, YuanJun
# DOC:          31-10-2025
# Topics:       Obesity for HealthierSG
# Data Source:  https://www.kaggle.com/datasets/suleymansulak/obesity-dataset/data
#===================================================================
library(data.table)    # for fast data manipulation
library(dplyr)         # for data wrangling
library(ggplot2)       # for plotting
library(caret)         # for ML
library(randomForest)  # Random Forest
library(corrplot)      # correlation plots
library(GGally)        # pairplots for numeric variables
library(caret)
library(readxl)
library(reshape2)
library(stringr)
library(rpart)
library(rpart.plot)
library(tidyr)

#part a - Data exploration 
#part b - Logistic Regression
#part c - CART
#part d - Random Forest

#------------------------------------------------------------------------------------------------------------------#
                                                                #Data preparation for EDA
#------------------------------------------------------------------------------------------------------------------#
setwd('/Users/krishika/Downloads')
obesity_df <- read_excel("Obesity_Dataset.xlsx")
obesity_df <- as.data.frame(obesity_df)

# For purpose of EDA, Convert numeric categorical variables to proper factors with correct labels for readability
obesity_df <- obesity_df %>%
  mutate(
    Sex = factor(Sex, levels = c(1, 2), labels = c("Male", "Female")),
    Overweight_Obese_Family = factor(Overweight_Obese_Family, levels = c(1, 2), labels = c("Yes", "No")),
    Consumption_of_Fast_Food = factor(Consumption_of_Fast_Food, levels = c(1, 2), labels = c("Yes", "No")),
    Frequency_of_Consuming_Vegetables = factor(Frequency_of_Consuming_Vegetables, 
                                               levels = c(1, 2, 3),
                                               labels = c("Rarely", "Sometimes", "Always")),
    Number_of_Main_Meals_Daily = factor(Number_of_Main_Meals_Daily, 
                                        levels = c(1, 2, 3),
                                        labels = c("1-2", "3", "3+")),
    Food_Intake_Between_Meals = factor(Food_Intake_Between_Meals,
                                       levels = c(1, 2, 3, 4),
                                       labels = c("Rarely", "Sometimes", "Usually", "Always")),
    Smoking = factor(Smoking, levels = c(1, 2), labels = c("Yes", "No")),
    Liquid_Intake_Daily = factor(Liquid_Intake_Daily,
                                 levels = c(1, 2, 3),
                                 labels = c("<1L", "1-2L", ">2L")),
    Calculation_of_Calorie_Intake = factor(Calculation_of_Calorie_Intake,
                                           levels = c(1, 2),
                                           labels = c("Yes", "No")),
    Physical_Excercise = factor(Physical_Excercise,
                                levels = c(1, 2, 3, 4, 5),
                                labels = c("No physical activity",
                                           "1-2 days",
                                           "3-4 days",
                                           "5-6 days",
                                           "6+ days")),
    Schedule_Dedicated_to_Technology = factor(Schedule_Dedicated_to_Technology,
                                              levels = c(1, 2, 3),
                                              labels = c("0-2 hours", "3-5 hours", ">5 hours")),
    Type_of_Transportation_Used = factor(Type_of_Transportation_Used,
                                         levels = c(1, 2, 3, 4, 5),
                                         labels = c("Automobile", "Motorbike", "Bike", 
                                                    "Public transportation", "Walking")),
    Class = factor(Class, levels = c(1, 2, 3, 4),
                   labels = c("Underweight", "Normal", "Overweight", "Obese"))
  )
table(obesity_df$Class, useNA = "ifany")

numeric_cols <- c("Age", "Height")


for(col in numeric_cols){
  x <- obesity_df[[col]]
  
  cat("====================================\n")
  cat("Column:", col, "\n")
  
  # Print summary statistics
  print(summary(x))
  
  # IQR-based outlier check
  Q1 <- quantile(x, 0.25)
  Q3 <- quantile(x, 0.75)
  IQR_val <- IQR(x)
  lower <- Q1 - 1.5*IQR_val
  upper <- Q3 + 1.5*IQR_val
  
  outliers <- x[x < lower | x > upper]
  
  if(length(outliers) == 0){
    cat("No significant outliers detected\n")
  } else {
    cat("Outliers detected:", length(outliers), "values\n")
  }
  cat("\n---------------------------------\n\n")
}

#===========================================================
# 1. Relationship: Age vs Obesity
#===========================================================
ggplot(obesity_df, aes(x = Age, fill = Class)) +
  geom_histogram(position = "fill", bins = 10, color = "white") +
  scale_y_continuous(labels = scales::percent) +
  scale_fill_manual(
    values = c(
      "Underweight" = "blue",
      "Normal" = "#008000",
      "Overweight" = "orange",
      "Obese" = "red"
    )
  ) +
  labs(title = "Relationship of Age and Obesity",
       x = "Age",
       y = "Proportion",
       fill = "Obesity Class") +
  theme(
    plot.title = element_text(size = 30, face = "bold"),
    axis.title = element_text(size = 30),
    axis.text = element_text(size = 30),
    legend.title = element_text(size = 30),
    legend.text = element_text(size = 30)
  )

ggplot(obesity_df, aes(x = Class, y = Age, fill = Class)) +
  geom_boxplot() +
  labs(
    title = "Age Distribution by Obesity Class",
    x = "Obesity Class",
    y = "Age"
  ) +
  scale_fill_manual(values = c(
    "Underweight" = "blue",
    "Normal" = "#008000",
    "Overweight" = "orange",
    "Obese" = "red"
  )) +
  theme_minimal(base_size = 16) +
  theme(
    plot.title = element_text(size = 20, face = "bold"),
    axis.title = element_text(size = 16),
    axis.text = element_text(size = 14),
    legend.position = "none"
  )

#===========================================================
# 2. Factor Variable Distributions by Obesity
#===========================================================

long_df <- pivot_longer(
  obesity_df,
  cols = c("Consumption_of_Fast_Food", "Frequency_of_Consuming_Vegetables",
           "Number_of_Main_Meals_Daily", "Food_Intake_Between_Meals",
           "Calculation_of_Calorie_Intake", "Liquid_Intake_Daily"),
  names_to = "Variable",
  values_to = "Value"
)

ggplot(long_df, aes(x = Value, fill = Class)) +
  geom_bar(position = "fill") +
  facet_wrap(~ Variable, scales = "free_x") +
  scale_y_continuous(labels = scales::percent) +
  scale_fill_manual(
    values = c(
      "Underweight" = "blue",
      "Normal" = "#008000",
      "Overweight" = "orange",
      "Obese" = "red"
    )
  ) +
  labs(
    y = "Proportion",
    x = "Category",
    fill = "Obesity Status",
    title = "Factor Variable Distributions by Obesity"
  ) +
  theme_minimal(base_size = 16)

#===========================================================
# 3. Relationship: Sex vs Obesity
#===========================================================
ggplot(obesity_df, aes(x = Sex, fill = Class)) +
  geom_bar(position = "fill") +
  scale_y_continuous(labels = scales::percent) +
  scale_fill_manual(values = c("Underweight" = "blue", "Normal" = "#008000",
                               "Overweight" = "orange", "Obese" = "red")) +
  labs(title = "Relationship of Sex and Obesity",
       x = "Sex",
       y = "Proportion") +
  theme(
    plot.title = element_text(size = 30, face = "bold"),
    axis.title = element_text(size = 30),
    axis.text = element_text(size = 30),
    legend.title = element_text(size = 30),
    legend.text = element_text(size = 30)
  )
table(obesity_df$Sex)            # counts
prop.table(table(obesity_df$Sex)) # proportions
#===========================================================
# 4. Family History vs Obesity
#===========================================================
ggplot(obesity_df, aes(x = Overweight_Obese_Family, fill = Class)) +
  geom_bar(position = "fill") +
  scale_y_continuous(labels = scales::percent) +
  scale_fill_manual(values = c("Underweight" = "blue", "Normal" = "#008000",
                               "Overweight" = "orange", "Obese" = "red")) +
  labs(title = "Family History of Obesity and Obesity Risk",
       x = "Family History of Obesity",
       y = "Proportion of Obesity") +
  theme(
    plot.title = element_text(size = 30, face = "bold"),
    axis.title = element_text(size = 30),
    axis.text = element_text(size = 30),
    legend.title = element_text(size = 30),
    legend.text = element_text(size = 30)
  )
prop.table(table(obesity_df$Overweight_Obese_Family))
#===========================================================
# 5. Fast Food Consumption vs Obesity
#===========================================================
ggplot(obesity_df, aes(x = Consumption_of_Fast_Food, fill = Class)) +
  geom_bar(position = "fill") +
  scale_y_continuous(labels = scales::percent) +
  scale_fill_manual(values = c("Underweight" = "blue", "Normal" = "#008000",
                               "Overweight" = "orange", "Obese" = "red")) +
  labs(title = "Fast Food Consumption and Obesity",
       x = "Frequency of Fast Food Consumption",
       y = "Proportion of Obesity") +
  theme(
    plot.title = element_text(size = 30, face = "bold"),
    axis.title = element_text(size = 30),
    axis.text = element_text(size = 30),
    legend.title = element_text(size = 30),
    legend.text = element_text(size = 30)
  )
prop.table(table(obesity_df$Consumption_of_Fast_Food))
#===========================================================
# 6. Vegetable Consumption vs Obesity
#===========================================================
ggplot(obesity_df, aes(x = Frequency_of_Consuming_Vegetables, fill = Class)) +
  geom_bar(position = "fill") +
  scale_y_continuous(labels = scales::percent) +
  scale_fill_manual(values = c("Underweight" = "blue", "Normal" = "#008000",
                               "Overweight" = "orange", "Obese" = "red")) +
  labs(title = "Vegetable Consumption and Obesity",
       x = "Frequency of Vegetable Consumption",
       y = "Proportion of Obesity") +
  theme(
    plot.title = element_text(size = 30, face = "bold"),
    axis.title = element_text(size = 30),
    axis.text = element_text(size = 30),
    legend.title = element_text(size = 30),
    legend.text = element_text(size = 30)
  )

#===========================================================
# 7. Number of Main Meals per Day vs Obesity
#===========================================================
ggplot(obesity_df, aes(x = Number_of_Main_Meals_Daily, fill = Class)) +
  geom_bar(position = "fill") +
  scale_y_continuous(labels = scales::percent) +
  scale_fill_manual(values = c("Underweight" = "blue", "Normal" = "#008000",
                               "Overweight" = "orange", "Obese" = "red")) +
  labs(title = "Number of Meals per Day and Obesity",
       x = "Number of Main Meals per Day",
       y = "Proportion of Obesity") +
  theme(
    plot.title = element_text(size = 30, face = "bold"),
    axis.title = element_text(size = 30),
    axis.text = element_text(size = 30),
    legend.title = element_text(size = 30),
    legend.text = element_text(size = 30)
  )

#===========================================================
# 8. Snacking / Food Intake Between Meals
#===========================================================
ggplot(obesity_df, aes(x = Food_Intake_Between_Meals, fill = Class)) +
  geom_bar(position = "fill") +
  scale_y_continuous(labels = scales::percent) +
  scale_fill_manual(values = c("Underweight" = "blue", "Normal" = "#008000",
                               "Overweight" = "orange", "Obese" = "red")) +
  labs(title = "Snacking Frequency and Obesity",
       x = "Food Intake Between Meals",
       y = "Proportion of Obesity") +
  theme(
    plot.title = element_text(size = 30, face = "bold"),
    axis.title = element_text(size = 30),
    axis.text = element_text(size = 30),
    legend.title = element_text(size = 30),
    legend.text = element_text(size = 30)
  )

#===========================================================
# 9. Smoking and Obesity
#===========================================================
ggplot(obesity_df, aes(x = Smoking, fill = Class)) +
  geom_bar(position = "fill") +
  scale_y_continuous(labels = scales::percent) +
  scale_fill_manual(values = c("Underweight" = "blue", "Normal" = "#008000",
                               "Overweight" = "orange", "Obese" = "red")) +
  labs(title = "Smoking and Obesity",
       x = "Smoking Status",
       y = "Proportion of Obesity") +
  theme(
    plot.title = element_text(size = 30, face = "bold"),
    axis.title = element_text(size = 30),
    axis.text = element_text(size = 30),
    legend.title = element_text(size = 30),
    legend.text = element_text(size = 30)
  )

#===========================================================
# 10. Liquid Intake per Day vs Obesity
#===========================================================
ggplot(obesity_df, aes(x = Liquid_Intake_Daily, fill = Class)) +
  geom_bar(position = "fill") +
  scale_y_continuous(labels = scales::percent) +
  scale_fill_manual(values = c("Underweight" = "blue", "Normal" = "#008000",
                               "Overweight" = "orange", "Obese" = "red")) +
  labs(title = "Liquid Intake and Obesity",
       x = "Liquid Intake (per day)",
       y = "Proportion of Obesity") +
  theme(
    plot.title = element_text(size = 30, face = "bold"),
    axis.title = element_text(size = 30),
    axis.text = element_text(size = 30),
    legend.title = element_text(size = 30),
    legend.text = element_text(size = 30)
  )

#===========================================================
# 11. Calorie Intake Calculation vs Obesity
#===========================================================
ggplot(obesity_df, aes(x = Calculation_of_Calorie_Intake, fill = Class)) +
  geom_bar(position = "fill") +
  scale_y_continuous(labels = scales::percent) +
  scale_fill_manual(values = c("Underweight" = "blue", "Normal" = "#008000",
                               "Overweight" = "orange", "Obese" = "red")) +
  labs(title = "Calorie Intake Calculation and Obesity",
       x = "Calorie Calculation",
       y = "Proportion of Obesity") +
  theme(
    plot.title = element_text(size = 30, face = "bold"),
    axis.title = element_text(size = 30),
    axis.text = element_text(size = 30),
    legend.title = element_text(size = 30),
    legend.text = element_text(size = 30)
  )

#===========================================================
# 12. Physical Exercise vs Obesity
#===========================================================
ggplot(obesity_df, aes(x = Physical_Excercise, fill = Class)) +
  geom_bar(position = "fill") +
  scale_y_continuous(labels = scales::percent) +
  scale_fill_manual(values = c("Underweight" = "blue", "Normal" = "#008000",
                               "Overweight" = "orange", "Obese" = "red")) +
  labs(title = "Physical Exercise and Obesity",
       x = "Physical Exercise Frequency",
       y = "Proportion of Obesity") +
  theme(
    plot.title = element_text(size = 30, face = "bold"),
    axis.title = element_text(size = 30),
    axis.text = element_text(size = 30),
    legend.title = element_text(size = 30),
    legend.text = element_text(size = 30)
  )

#===========================================================
# 13. Technology Use vs Obesity
#===========================================================
ggplot(obesity_df, aes(x = Schedule_Dedicated_to_Technology, fill = Class)) +
  geom_bar(position = "fill") +
  scale_y_continuous(labels = scales::percent) +
  scale_fill_manual(values = c("Underweight" = "blue", "Normal" = "#008000",
                               "Overweight" = "orange", "Obese" = "red")) +
  labs(title = "Time Spent on Technology and Obesity",
       x = "Technology Usage Schedule",
       y = "Proportion of Obesity") +
  theme(
    plot.title = element_text(size = 30, face = "bold"),
    axis.title = element_text(size = 30),
    axis.text = element_text(size = 30),
    legend.title = element_text(size = 30),
    legend.text = element_text(size = 30)
  )

#===========================================================
# 14. Transportation Type vs Obesity
#===========================================================
ggplot(obesity_df, aes(x = Type_of_Transportation_Used, fill = Class)) +
  geom_bar(position = "fill") +
  scale_y_continuous(labels = scales::percent) +
  scale_fill_manual(values = c("Underweight" = "blue", "Normal" = "#008000",
                               "Overweight" = "orange", "Obese" = "red")) +
  labs(title = "Transportation Type and Obesity",
       x = "Transportation Type",
       y = "Proportion of Obesity") +
  theme(
    plot.title = element_text(size = 20, face = "bold"),
    axis.title = element_text(size = 20),
    axis.text = element_text(size = 20),
    legend.title = element_text(size = 20),
    legend.text = element_text(size = 20)
  )


#===========================================================
# 14. height vs Obesity
#===========================================================
ggplot(obesity_df, aes(x = Height, fill = Class)) +
  geom_histogram(position = "fill", bins = 10, color = "white") +
  scale_y_continuous(labels = scales::percent) +
  scale_fill_manual(
    values = c(
      "Underweight" = "blue",
      "Normal" = "#008000",
      "Overweight" = "orange",
      "Obese" = "red"
    )
  ) +
  labs(title = "Relationship of height and Obesity",
       x = "Height",
       y = "Proportion",
       fill = "Obesity Class") +
  theme(
    plot.title = element_text(size = 30, face = "bold"),
    axis.title = element_text(size = 30),
    axis.text = element_text(size = 30),
    legend.title = element_text(size = 30),
    legend.text = element_text(size = 30)
  )
#but most likely due to ...
ggplot(obesity_df, aes(x = Sex, y = Height, fill = Sex)) +
  geom_boxplot() +
  labs(
    title = "Height Distribution by Gender",
    x = "Gender",
    y = "Height (cm)"
  ) +
  scale_fill_manual(values = c("Male" = "blue", "Female" = "pink")) +
  theme_minimal(base_size = 16)

#===========================================================
                #Heatmap of all categorical variables
#===========================================================
# Select only the categorical columns (factors)
cat_vars <- obesity_df %>% select(where(is.factor))

# Create a long-form table of all pairwise combinations
heatmap_data <- expand.grid(var1 = names(cat_vars), var2 = names(cat_vars)) %>%
  rowwise() %>%
  mutate(
    prop = if (var1 == var2) {
      1  # diagonal
    } else {
      # proportion of matching levels
      tbl <- table(cat_vars[[var1]], cat_vars[[var2]])
      max(tbl) / sum(tbl)  # normalized by total
    }
  )

# Plot heatmap
ggplot(heatmap_data, aes(x = var1, y = var2, fill = prop)) +
  geom_tile(color = "white") +
  scale_fill_gradient(low = "white", high = "red") +
  labs(
    title = "Full Heatmap of Categorical Variables",
    x = "Variable 1",
    y = "Variable 2",
    fill = "Proportion / Strength"
  ) +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))
#===========================================================
                  #Multivariate analysis
#===========================================================

# Age by Obesity Class and Sex
ggplot(obesity_df, aes(x = Class, y = Age, fill = Sex)) +
  geom_boxplot() +
  labs(title = "Age Distribution by Obesity Class and Sex",
       x = "Obesity Class", y = "Age") +
  theme_minimal(base_size = 16)

ggplot(obesity_df, aes(x = Physical_Excercise, y = Age, fill = Class)) +
  geom_boxplot() +
  labs(title = "Age Distribution by Physical Exercise and Obesity Class",
       x = "Physical Exercise Frequency", y = "Age") +
  scale_fill_manual(values = c("Underweight"="blue","Normal"="#008000","Overweight"="orange","Obese"="red")) +
  theme_minimal(base_size=14)

ggplot(obesity_df, aes(x = Consumption_of_Fast_Food, fill = Class)) +
  geom_bar(position = "fill") +
  facet_wrap(~Frequency_of_Consuming_Vegetables) +
  labs(title = "Obesity Class by Fast Food & Vegetable Consumption", x = "Consumption of Fast Food", y = "Proportion") +
  scale_fill_manual(values=c("Underweight"="blue","Normal"="#008000","Overweight"="orange","Obese"="red")) +
  theme(
    plot.title = element_text(size = 30, face = "bold"),
    axis.title = element_text(size = 30),
    axis.text = element_text(size = 30),
    legend.title = element_text(size = 30),
    legend.text = element_text(size = 30)
  )

ggplot(obesity_df, aes(x = Type_of_Transportation_Used, fill = Physical_Excercise)) +
  geom_bar(position = "stack") +  # stacked counts
  labs(
    title = "Physical Exercise Levels by Transportation Type",
    x = "Transportation Type",
    y = "Number of People",
    fill = "Physical Exercise"
  ) +
  theme_minimal(base_size = 14)
#------------------------------------------------------------------------------------------------------------------#
                                                              #Logistic Regression
#------------------------------------------------------------------------------------------------------------------#
###############################################################################
# STEP 0: Load libraries
###############################################################################
df <- read_excel("Obesity_Dataset.xlsx")

###############################################################################
# STEP 1: Basic cleaning and type conversion for variables we'll use
###############################################################################

# Quick check of columns
names(df)

# We'll keep only variables that are reasonable predictors
# (you can add/remove later if you want to test impact)
df <- df %>%
  mutate(
    Sex = factor(Sex, levels = c(1,2), labels = c("Male","Female")),
    Overweight_Obese_Family = factor(Overweight_Obese_Family,
                                     levels = c(1,2),
                                     labels = c("Yes","No")),
    Smoking = factor(Smoking,
                     levels = c(1,2),
                     labels = c("Yes","No")),
    Consumption_of_Fast_Food = factor(Consumption_of_Fast_Food),
    Frequency_of_Consuming_Vegetables = factor(Frequency_of_Consuming_Vegetables),
    Physical_Excercise = factor(Physical_Excercise),
    Food_Intake_Between_Meals = factor(Food_Intake_Between_Meals),
    Schedule_Dedicated_to_Technology = factor(Schedule_Dedicated_to_Technology),
    Type_of_Transportation_Used = factor(Type_of_Transportation_Used),
    
    Age = as.numeric(Age),
    Height = as.numeric(Height),
    
    Class = as.numeric(Class)  # we will recode this below
  )

# sanity check
summary(df$Class)
table(df$Class)


###############################################################################
# STEP 2: Create binary outcome for logistic regression
###############################################################################
# We turn multi-class obesity status into a preventive-health "risk flag".
#
# Healthier SG story:
# - We're interested in early identification of higher-risk individuals.
# - We'll define "AtRisk" = overweight or obese categories.
#
# Assumption:
#   Class >= 3  means Overweight / Obese
#   Class <  3  means Normal / Underweight
#
# This matches typical datasets where 1-2 are Normal-ish / Not high risk.

df <- df %>%
  mutate(
    obesity_binary = ifelse(Class >= 3, "AtRisk", "NotAtRisk")
  )

df$obesity_binary <- factor(df$obesity_binary,
                            levels = c("NotAtRisk", "AtRisk"))

table(df$obesity_binary)
prop.table(table(df$obesity_binary)) * 100


###############################################################################
# STEP 3: Train / test split (70/30)
###############################################################################
set.seed(123)
n <- nrow(df)
train_index <- sample(seq_len(n), size = 0.7 * n)

train_df <- df[train_index, ]
test_df  <- df[-train_index, ]

prop.table(table(train_df$obesity_binary)) * 100
prop.table(table(test_df$obesity_binary)) * 100


###############################################################################
# STEP 4: Fit logistic regression model
###############################################################################
# We'll predict obesity risk ("AtRisk" vs "NotAtRisk")
# using lifestyle and behaviour variables.

log_model <- glm(
  obesity_binary ~ Age +
    Height +
    Overweight_Obese_Family +
    Consumption_of_Fast_Food +
    Frequency_of_Consuming_Vegetables +
    Food_Intake_Between_Meals +
    Physical_Excercise +
    Smoking +
    Schedule_Dedicated_to_Technology,
  data = train_df,
  family = binomial
)

summary(log_model)

# Model fit check
log_model$null.deviance
log_model$deviance
# ↓ If Residual deviance << Null deviance, model is doing better than guessing.


###############################################################################
# STEP 5: Predict on test set
###############################################################################
log_prob <- predict(log_model, newdata = test_df, type = "response")

# classify using 0.5 cutoff
log_pred <- ifelse(log_prob > 0.5, "AtRisk", "NotAtRisk")
log_pred <- factor(log_pred, levels = c("NotAtRisk", "AtRisk"))

# ground truth
truth <- test_df$obesity_binary

# confusion matrix
log_cm <- table(Predicted = log_pred, Actual = truth)
log_cm

# accuracy
log_accuracy <- mean(log_pred == truth)
log_accuracy

###############################################################################
# STEP 6: Error analysis (FPR, FNR)
###############################################################################
# Extract cells with safety against missing levels:
TN <- ifelse(!is.na(log_cm["NotAtRisk","NotAtRisk"]), log_cm["NotAtRisk","NotAtRisk"], 0)
FP <- ifelse(!is.na(log_cm["AtRisk","NotAtRisk"]),    log_cm["AtRisk","NotAtRisk"],    0)
FN <- ifelse(!is.na(log_cm["NotAtRisk","AtRisk"]),    log_cm["NotAtRisk","AtRisk"],    0)
TP <- ifelse(!is.na(log_cm["AtRisk","AtRisk"]),       log_cm["AtRisk","AtRisk"],       0)

FPR <- FP / (FP + TN)  # "false alarm": predicted AtRisk but actually NotAtRisk
FNR <- FN / (FN + TP)  # "missed high-risk": predicted NotAtRisk but actually AtRisk

FPR
FNR





cm_df <- as.data.frame(as.table(log_cm))
ggplot(cm_df, aes(Actual, Predicted, fill = Freq)) +
  geom_tile() +
  geom_text(aes(label = Freq), color = "white", size = 6) +
  scale_fill_gradient(low = "steelblue", high = "darkred") +
  theme_minimal() +
  labs(title = "Logistic Regression Confusion Matrix", fill = "Count")



ggplot(df, aes(x = obesity_binary, fill = obesity_binary)) +
  geom_bar() +
  geom_text(stat = "count", aes(label = after_stat(count)), vjust = -0.3) +
  theme_minimal() +
  labs(title = "Distribution of Obesity Risk Classes",
       x = "Risk Group", y = "Count", fill = "Category")


# Extract coefficients into a clean data frame
coef_table <- summary(log_model)$coefficients

# Round to make it readable
coef_table <- round(coef_table, 4)

# Convert to a dataframe for exporting or plotting
coef_df <- as.data.frame(coef_table)
coef_df <- tibble::rownames_to_column(coef_df, "Variable")

# Rename columns
names(coef_df) <- c("Variable", "Estimate", "Std_Error", "Z_Value", "P_Value")

# Print the table
coef_df

# Assuming you already have coef_df from:
# coef_df <- as.data.frame(summary(log_model)$coefficients)
# coef_df <- tibble::rownames_to_column(coef_df, "Variable")


# Extract base variable name (remove trailing numbers and extra category labels)
coef_df <- coef_df %>%
  mutate(BaseVar = str_replace(Variable, "([0-9]+$)", "")) %>%  # remove trailing numbers
  mutate(BaseVar = str_replace(BaseVar, "[:_]+$", ""))          # remove trailing punctuation

# Group by base variable
grouped_summary <- coef_df %>%
  group_by(BaseVar) %>%
  summarise(
    n_levels = n(),
    avg_effect = mean(Estimate),
    min_p = min(P_Value),
    effect_direction = case_when(
      avg_effect > 0 ~ "Increases obesity risk",
      avg_effect < 0 ~ "Decreases obesity risk",
      TRUE ~ "No clear effect"
    )
  ) %>%
  arrange(min_p)

# View clean summary table
grouped_summary



#------------------------------------------------------------------------------------------------------------------#
                                                              #CART
#------------------------------------------------------------------------------------------------------------------#

# Train the CART model
cart_model <- rpart(obesity_binary ~ Age + Height + Sex + Overweight_Obese_Family +
                      Consumption_of_Fast_Food + Frequency_of_Consuming_Vegetables +
                      Food_Intake_Between_Meals + Physical_Excercise + Smoking +
                      Schedule_Dedicated_to_Technology + Type_of_Transportation_Used,
                    data = train_df, method = 'class',
                    control = rpart.control(minsplit = 2, cp = 0))

# Determine optimal cp using 1-SE rule
cp_table <- cart_model$cptable
cap <- cp_table[which.min(cp_table[,"xerror"]), "xerror"] +
  cp_table[which.min(cp_table[,"xerror"]), "xstd"]

i <- 1
while (cp_table[i,"xerror"] > cap) i <- i + 1
cp_opt <- ifelse(i > 1, sqrt(cp_table[i,1] * cp_table[i-1,1]), 1)
print(cp_opt)
# Prune the tree
cart_opt <- prune(cart_model, cp = cp_opt)

###############################################################################
# Evaluate CART Performance
###############################################################################
pred_cart <- predict(cart_opt, newdata = test_df, type = "class")
cm_cart <- table(Predicted = pred_cart, Actual = test_df$obesity_binary)
cm_cart

accuracy_cart <- mean(pred_cart == test_df$obesity_binary)
accuracy_cart

# False positive and false negative rates
TN <- ifelse(!is.na(cm_cart["NotAtRisk","NotAtRisk"]), cm_cart["NotAtRisk","NotAtRisk"], 0)
FP <- ifelse(!is.na(cm_cart["AtRisk","NotAtRisk"]), cm_cart["AtRisk","NotAtRisk"], 0)
FN <- ifelse(!is.na(cm_cart["NotAtRisk","AtRisk"]), cm_cart["NotAtRisk","AtRisk"], 0)
TP <- ifelse(!is.na(cm_cart["AtRisk","AtRisk"]), cm_cart["AtRisk","AtRisk"], 0)

FPR <- FP / (FP + TN)
FNR <- FN / (FN + TP)

FPR; FNR

###############################################################################
# Visualizations for Report and Presentation
###############################################################################
# 1. Confusion Matrix Heatmap
cm_df <- as.data.frame(as.table(cm_cart))
ggplot(cm_df, aes(Actual, Predicted, fill = Freq)) +
  geom_tile() +
  geom_text(aes(label = Freq), color = "white", size = 6) +
  scale_fill_gradient(low = "steelblue", high = "darkred") +
  theme_minimal() +
  labs(title = paste0("CART Confusion Matrix (Accuracy = ", round(accuracy_cart,3), ")"),
       fill = "Count")

# 2. Variable Importance Plot
vi <- cart_opt$variable.importance
vi <- 100 * vi / sum(vi)
vi_df <- data.frame(Variable = names(vi), Importance = as.numeric(vi))

ggplot(vi_df, aes(x = reorder(Variable, Importance), y = Importance, fill = Importance)) +
  geom_col() +
  coord_flip() +
  scale_fill_gradient(low = "steelblue", high = "darkred") +
  theme_minimal() +
  labs(title = "CART Variable Importance (%)", x = "", y = "Importance (%)")

# 3. CART Tree Plot
rpart.plot(cart_model, nn = TRUE, main = "Maximal CART Tree ")
rpart.plot(cart_opt, nn = TRUE, main = "Pruned CART Tree (1-SE Rule)")
summary(cart_opt)
###############################################################################
# Export Plots 
###############################################################################
#ggsave("CART_ConfusionMatrix.png", width = 7, height = 5, dpi = 300)
#ggsave("CART_VariableImportance.png", width = 7, height = 5, dpi = 300)
#png("CART_Tree.png", width = 1200, height = 800, res = 150)
#rpart.plot(cart_opt, nn = TRUE, main = "Pruned CART Tree (1-SE Rule)")
#dev.off()

###############################################################################
# END of CART Model
###############################################################################


#------------------------------------------------------------------------------------------------------------------#
                                                        #Random Foresst
#------------------------------------------------------------------------------------------------------------------#


# Load dataset
excel_sheets("Obesity_Dataset.xlsx")
obesity.dt <- as.data.table(read_excel("Obesity_Dataset.xlsx", sheet = "Obesity_Dataset "))

# Check structure
str(obesity.dt)
summary(obesity.dt)

# Convert variables
# Age and Height are numeric; all others except Class are categorical
categorical_vars <- setdiff(names(obesity.dt),
                            c("Age", "Height", "Class"))

# Convert categorical columns to factor
obesity.dt[, (categorical_vars) := lapply(.SD, as.factor), .SDcols = categorical_vars]

# Convert target variable Class to factor
obesity.dt$Class <- as.factor(obesity.dt$Class)

# Train-test split (70/30)
set.seed(123)
trainIndex <- createDataPartition(obesity.dt$Class, p = 0.7, list = FALSE)
train <- obesity.dt[trainIndex, ]
test  <- obesity.dt[-trainIndex, ]

rf_model <- randomForest(Class ~ ., data = train, ntree = 500, mtry = 3,
                         importance = TRUE)

print(rf_model)

# Evaluate on test set
rf_pred <- predict(rf_model, newdata = test)
conf_mat <- confusionMatrix(rf_pred, test$Class)
print(conf_mat)

plot(rf_model)

legend("topright",
       legend = paste("Class", colnames(rf_model$err.rate)),
       col = 1:ncol(rf_model$err.rate),
       lty = 1, lwd = 2, cex = 0.9,
       bg = "white", box.lwd = 0.5, title = "Error Lines")

# Variable importance plot
importance_df <- importance(rf_model)
varImpPlot(rf_model, main = "Variable Importance - Random Forest Model")

# Extract by-class statistics from confusionMatrix
by_class <- as.data.frame(conf_mat$byClass)

# Calculate FNR and FPR
by_class$FNR <- 1 - by_class$Sensitivity
by_class$FPR <- 1 - by_class$Specificity

# Show FNR and FPR for each class
fnr_fpr_results <- by_class[, c("FNR", "FPR")]
print(fnr_fpr_results)

# Optional: compute macro averages
overall_fnr <- mean(fnr_fpr_results$FNR, na.rm = TRUE)
overall_fpr <- mean(fnr_fpr_results$FPR, na.rm = TRUE)

cat("Overall FNR:", round(overall_fnr, 3), "\n")
cat("Overall FPR:", round(overall_fpr, 3), "\n")



