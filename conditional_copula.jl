using CSV, DataFrames, XLSX, Dates
using Statistics, StatsBase
using HypothesisTests
using Plots
using Printf
using StateSpaceModels
using Combinatorics
using Copulas
using Distributions, StatsBase
using Clustering
using Distances
#using VectorAutoregressions
using Pkg 
using LinearAlgebra


# Get arguments (equivalent to commandArgs in R)
#ARGS = Base.ARGS
file_path = raw"raw_data\data.xlsx"
output_folder_path = raw"output"

# Create output directory
isdir(output_folder_path) || mkpath(output_folder_path)

# Working directory
#cd(dirname(@__FILE__))  # Equivalent to setting script's directory as wd
#wd_path = pwd()
wd_path = output_folder_path

println("Working directory set to: ", wd_path)
println("Processing file: ", file_path)

# Read Excel and CSV files
df = XLSX.readtable(file_path, "Sheet1") |> DataFrame

# Constants
lower_thresh = 0.7

# Create 24-hour lag and lead
n = nrow(df)
demand = df.Demand
demand_p24 = [i > 24 ? demand[i - 24] : missing for i in 1:n]
demand_f24 = [i <= n - 24 ? demand[i + 24] : missing for i in 1:n]

# Calculate ddemand1 with lower threshold replacement logic
demand1 = Vector{Float64}(undef, n)
for i in 1:n
    if isnan(demand[i]) || demand[i] < lower_thresh
        candidates = skipmissing([demand_p24[i], demand_f24[i]])
        dd = isempty(candidates) ? lower_thresh : maximum(candidates)
    else
        dd = demand[i]
    end
    demand1[i] = max(dd, lower_thresh)
end

# Add to DataFrame
df[!, :ddemand1] = demand1


# Show basic stats
println("Summary statistics of adjusted demand:")
describe(df.ddemand1)

# Replace Demand with ddemand1
df.Demand = df.ddemand1

# Store to `data` variable
data = df

function plot_variables(column::AbstractString, time_block)
    plt = plot(title = "$column for all timeblocks",  ylim = (0, 1.5), xlabel = "Index", ylabel = "$column")

    
    sub_vals = data[data.Timeblock .== time_block, column]
    plot!(1:length(sub_vals), sub_vals, label = "Timeblock $time_block")

    display(plt)
end


# Count of NAs (should be 0 if filled)
println("NA count in Demand: ", count(ismissing, data.Demand))

# Filter relevant columns
ts_data_cols = filter(col -> occursin(r"demand$|Demand$|_solar$|_wind$", col), names(data))

println("Time series columns to model:")
foreach(println, ts_data_cols)

# DataFrames to collect residuals
residuals_df = data[:, [:Year, :Month, :Day, :Timeblock]]

for col in ts_data_cols
    println("\n--- Processing time series: ", col, " ---")
    try
        # Remove missing and try to convert to Float64
        raw_vals = skipmissing(data[!, col])
        y_vec = Float64.(collect(raw_vals))  # Convert Any -> Float64 safely
        
        result = ADFTest(y_vec, :constant, 1)  # :nc = no constant (use :c or :ct as needed)
        #println("ADF Test Statistic: ", result.statistic)
        println("P-value: ", pvalue(result))
        #println("Lags used: ", result.lags)
        println("Conclusion: ", pvalue(result) < 0.05 ? "Stationary (Reject H₀)" : "Non-Stationary (Fail to reject H₀)")

    catch e
        println("⚠️ Skipping ", col, " due to error: ", e)
    end
end

# Dictionaries to store results

Residual_Values = Dict{Any, Any}()

ts_data_cols

for col in ts_data_cols
    println("----- Fitting State Space Kalman Filter for: $col -----")

    try
        # Clean the data
        raw_vals = skipmissing(data[!, col])
        y_vec = Float64.(collect(raw_vals))
        
            # Plot the data
        p = plot(y_vec, title="$col", xlabel="Time", ylabel="Level", lw=0.5, color = :black)

        # Create output path
        actual_data_folder = joinpath(output_folder_path, "Actual Data")
        isdir(actual_data_folder) || mkpath(actual_data_folder)

        # Save the figure
        savefig(p, joinpath(actual_data_folder, "$(col).png"))
    
        model = nothing
        
        
        X = zeros(Float64, length(y_vec), 0)  # empty regressor matrix

        model = BasicStructural(y_vec, 24)

        fitted_model = StateSpaceModels.fit!(model)
        kalman_fit = kalman_filter(fitted_model)
    
        residual = kalman_fit.v
        resid = [x[1] for x in residual]

        p = plot( resid , title="Residuals for $col", xlabel="Time", ylabel="Residual", lw=0.5, colour = :orange)
        savefig(p, joinpath(output_folder_path, "Residuals_$(col).png"))

        # Store model and results
        #TS_Model_list[col] = model
        #Fitted_Values[col] = fitted(model)
        Residual_Values[col] = resid

        println("✅ Model fitted for $col")

    catch e
        println("❌ Skipping $col due to error: ", e)
    end
end


residual_df = DataFrame(Residual_Values)
residual_df[!, :Year] = data.Year
residual_df[!, :Month] = data.Month
residual_df[!, :Day] = data.Day
residual_df[!, :Timeblock] = data.Timeblock
residual_df.Quart = ceil.(Int, data.Month ./ 3)


fitted = Dict()
for col in ts_data_cols
    raw_vals = skipmissing(data[!, col])
    residual_col = residual_df[!, col]
    y_vec = Float64.(collect(raw_vals))
    fit = y_vec - residual_col
    fitted[col] = fit
end

fitted_df = DataFrame(fitted)
fitted_df[!, :Year] = data.Year
fitted_df[!, :Month] = data.Month
fitted_df[!, :Timeblock] = data.Timeblock
fitted_df.Quart = ceil.(Int, data.Month ./ 3)

fit_matrix = Matrix(fitted_df[!, ts_data_cols])


#################################################################### Single Variable Modelling ################################################################################
X = Matrix(residual_df[!,ts_data_cols])

joint_matrix = hcat(

    X[1:end-1,:], 
    X[2:end, :]

)

SklarType_temporal_residuals = SklarDist{GaussianCopula, NTuple{18, Laplace}}

# Transpose if needed, but wrap with Matrix to avoid Adjoint issues
D = fit(SklarType_temporal_residuals, Matrix(joint_matrix'))
SklarTypecross_section= SklarDist{GaussianCopula, NTuple{9, Laplace}}
D_cross = fit(SklarTypecross_section, X')

data_dist = D_cross.m

R = D.C.Σ

R11 = R[1:9,1:9]
R12 = R[1:9,10:18]
R21 = R[10:18, 1:9]
R22 = R[10:18,10:18]

omega = R11 - R12*inv(R22)*R21
# Step 1: Force symmetry
omega_sym = (omega + omega') / 2
# Step 2: Add jitter (diagonal perturbation)
jitter = 1e-10
#Step 3: Add jitters for numerical stability
omega_pd = omega_sym + jitter * I
#Step 4: Compute the Mean
B = R21*inv(R11)


sample_dict = Dict()

for sample in 1:100

    simulated_list = Dict()
    simulated_levels = Dict()

    C0 = GaussianCopula(R11)
    X0 = rand(C0,1)

    U0 = Vector{Float64}(undef, 9)
    
    for dim in 1:9
        dist_data = data_dist[dim]                   # e.g., Laplace, Normal, etc.
        #p = cdf(Normal(0,1), xt[dim])
        q = quantile(dist_data, X0[dim])             # inverse transform
        U0[dim] = q
    end
    
    simulated_list[0] = X0
    simulated_levels[0] = U0

    for t in 1:8759
        #μ = vec(B * simulated_list[t-1])  # ensures it's a 1D vector
        #C_t1 = MvNormal(μ, omega_pd)
        #vt = rand(C_t1,1)
        C_t1 = GaussianCopula(omega_pd)
        vt = rand(C_t1,1) + B * simulated_list[t-1]
        uniform_sample = cdf.(Normal(0,1), vt)
        #xt = vt + simulated_list[t-1] 
        ut = Vector{Float64}(undef, 9)
        
        for dim in 1:9
            dist_data = data_dist[dim]                   # e.g., Laplace, Normal, etc.
            #p = cdf(Normal(0,1), xt[dim])
            q = quantile(dist_data, uniform_sample[dim])             # inverse transform
            ut[dim] = q
        end
        
        simulated_list[t] = uniform_sample
        simulated_levels[t] = ut
    end

    # Convert to a DataFrame
    rows = []

    for t in 0:8759
        xt = vec(simulated_levels[t])           # Flatten column vector to row
        push!(rows, xt')             # Combine time `t` with row data
    end

    gaussian_simulation = DataFrame(vcat(rows...), ts_data_cols)
    gauss_sim = Matrix(gaussian_simulation)
    gaussian_simulation_fit = gauss_sim + fit_matrix


    sample_dict[sample] = DataFrame(gaussian_simulation_fit, ts_data_cols)

end

for var in ts_data_cols
    # Collect data for the current variable across all samples
    variable_data = [sample_dict[sample][!, var] for sample in keys(sample_dict)]
    
    # Convert the list of vectors into a matrix (samples x time points)
    data_matrix = hcat(variable_data...)'
    
    # Create a plot
    p = plot(title = "Simulated Paths for $(var)", xlabel = "Time", ylabel = "Value")
    
    # Plot each sample path
    for i in 1:size(data_matrix, 1)
        plot!(p, data_matrix[i, :], label = false)
    end
    
    plot!(p, data[!, var], color = RGBA(1, 0, 0, 0.3), linewidth = 2, label = "Original Data")

    # Save the plot to the specified output path
    savefig(p, joinpath(output_folder_path, "$(var)_simulated_paths.png"))
end

