"""
Brian Arias

"""


import pandas as pd

def import_data(file_name):
    # Read the CSV file
    data = pd.read_csv(file_name)
    
    # Keep only the columns that we need
    columns_to_keep = [
        'dbn', 'school_name', 'NTA', 'graduation_rate', 'pct_stu_safe', 
        'attendance_rate', 'college_career_rate', 'language_classes', 
        'advancedplacement_courses', 'method1', 'overview_paragraph'
    ]
    data = data[columns_to_keep]
    
    # Clean up data by removing the missing values
    data = data.dropna(subset=['graduation_rate'])

    # Return clean data
    return data


def impute_numeric_cols(df):

    # replace missing values with median of the columns
    
    medians = df.median(numeric_only=True)
    
    df = df.fillna(medians)
    
    return df


def compute_count_col(df, col):
    
    # Convert string into a list of words by separating with a comma and then get the length of that list
    counts = df[col].str.split(',').str.len()
    
    # If there were no classes offered, fill it with 0
    counts = counts.fillna(0)
    
    return counts

def encode_categorical_col(col):
   
    #Main encoding work
    encoded_df = col.str.get_dummies(sep=', ')
    
    #Sort columns alphabetically
    encoded_df = encoded_df.sort_index(axis=1)
    
    #K - 1 columns
    final_df = encoded_df.iloc[:, :-1]
    
    return final_df

def split_test_train(df, xes_col_names, y_col_name, frac=0.25, random_state=922): # [cite: 120, 122, 123, 125]

    #Create test set
    df_test = df.sample(frac=frac, random_state=random_state) 
    
    # 2. Make a clean copy of the original dataframe for the training set
    df_train = df.copy() 
    
    #remove test rows
    df_train = df_train.drop(df_test.index) # 
    
   
    #Return the requested columns
    return df_train[xes_col_names], df_test[xes_col_names], df_train[y_col_name], df_test[y_col_name] 

def compute_lin_reg(xes, yes):
    # Get std
    sd_x = xes.std()
    sd_y = yes.std()
    
    #Calculate correlation
    r = xes.corr(yes)
    
    # Calculate slope
    theta_1 = r * (sd_y / sd_x)
    
    # Calculate y-intercept
    theta_0 = yes.mean() - (theta_1 * xes.mean())
    
    # Return theta_0, theta_1
    return theta_0, theta_1

def predict(xes, theta_0, theta_1):
    
    predicted_values = theta_0 + (theta_1 * xes)
    
    return predicted_values

def mse_loss(y_actual, y_estimate):
    # Calculate the error
    error = y_actual - y_estimate
    
    # Square the error
    squared_error = error ** 2
    
    # 3. Calculate the mean squared errors
    mse = squared_error.mean()
    
    return mse

def rmse_loss(y_actual, y_estimate):

    #square root of MSE
   
    mse = mse_loss(y_actual, y_estimate)
    
    rmse = mse ** 0.5
    
    return rmse

def compute_error(y_actual, y_estimate, loss_fnc=mse_loss):
    
    error_score = loss_fnc(y_actual, y_estimate)
    
    return error_score



def test_mse_loss(loss_fnc=mse_loss):
    
    #Dummy data
    test_real = pd.Series([0])
    test_estimate = pd.Series([2])
    
    result = loss_fnc(test_real, test_estimate)
    
    if result == 4.0:
        return True
    else:
        return False
    
def test_predict(predict_fnc=predict):
    # Dummy data
    test_xes = pd.Series([1, 2])
    test_theta_0 = 10
    test_theta_1 = 5
    
    result = predict_fnc(test_xes, test_theta_0, test_theta_1)
    
    expected_value = [15, 20]
    
    # Check the results
    if list(result) == expected_value:
        return True
    else:
        return False
    
def test_compute_count_col(compute_fnc=compute_count_col):
    # Dummy data
    dummy_df = pd.DataFrame({
        'classes': ['Math, Science', 'English']
    })
     
    result = compute_fnc(dummy_df, 'classes')
    
    real_value = [2, 1]
    
    #Makes sure that what is being passed is
    
    if not isinstance(result, pd.Series):
        return False
        
    # Verify the numbers match
    if list(result) == real_value:
        return True
    else:
        return False
