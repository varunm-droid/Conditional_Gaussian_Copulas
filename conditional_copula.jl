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
using Dates, DataFrames
using Parquet2: Dataset


output_folder_path = raw"output"

# Create output directory
isdir(output_folder_path) || mkpath(output_folder_path)

# Folder path
folder_path = "data/"

# Get list of parquet files
files = filter(f -> endswith(f, ".parquet"), readdir(folder_path, join=true))

dfs = Vector{DataFrame}(undef, length(files))

for i in eachindex(files)
    file = files[i]
    ds = Dataset(file)
    df = DataFrame(ds; copycols = false)
    dfs[i] = df
    println("processed $file")
end

fmt = dateformat"dd/mm/yyyy"

# Ensure Date column is of Date type
for df in dfs
    if !isa(df.Date[1], Date)
        df.Date = Date.(df.Date, Ref(fmt))  # convert if stored as string
    end
end

date_range = collect(Date(2023,1,1):Day(1):Date(2025,5,1))

subset_dfs = Dict{Any, DataFrame}()

for (i, df) in pairs(dfs)
    close_vals = Float64[]

    for d in date_range
        df_day = df[df.Date .== d, :]

        if nrow(df_day) == 1
            v = log(df_day.Close[1])
            push!(close_vals, v === missing ? NaN : Float64(v))
        else
            push!(close_vals, NaN)
        end
    end
    new_df =  DataFrame(Date = date_range, Close = close_vals)
    subset_dfs[i] = new_df
end


Residual_Values = Dict{Any, Vector}()

ts_data_cols = ["Close"]

for i in keys(subset_dfs)

    if i > 10
        break
    end 

    data = subset_dfs[i]

    for col in ts_data_cols
        println("----- Fitting State Space Kalman Filter for: Data $i -----")

        try
            # Clean the data
            raw_vals = skipmissing(data[!, col])
            y_vec = Float64.(collect(raw_vals))
            
                # Plot the data
            p = plot(y_vec, title="Stock_$i", xlabel="Time", ylabel="Level", lw=0.5, color = :black)

            # Create output path
            actual_data_folder = joinpath(output_folder_path, "Actual Data")
            residual_data_folder = joinpath(output_folder_path, "Residual_Folder")

            isdir(actual_data_folder) || mkpath(actual_data_folder)
            isdir(residual_data_folder) || mkpath(residual_data_folder)

            # Save the figure
            savefig(p, joinpath(actual_data_folder, "Stock_$i.png"))
        
            model = nothing
            
            X = zeros(Float64, length(y_vec), 0)  # empty regressor matrix

            model = BasicStructural(y_vec, 7)

            fitted_model = StateSpaceModels.fit!(model)
            kalman_fit = kalman_filter(fitted_model)
        
            residual = kalman_fit.v
            resid = [x[1] for x in residual]

            p = plot( resid[10:end] , title="Residuals for Stock_$i", xlabel="Time", ylabel="Residual", lw=0.5, colour = :orange)
            savefig(p, joinpath(residual_data_folder, "Residuals_$i.png"))

            # Store model and results
            #TS_Model_list[col] = model
            #Fitted_Values[col] = fitted(model)
            Residual_Values[i] = resid

            println("✅ Model fitted for Data_$i")

        catch e
            println("❌ Skipping Data_$i due to error: ", e)
        end
    end

end

residual_df = DataFrame(Residual_Values)
residual_df.Date = date_range

# fitted = Dict()
# actuals = Dict()

# for i in keys(subset_dfs)

#     if i > 10
#         break
#     end

#     data = subset_dfs[i]
#     for col in ts_data_cols
#         raw_vals = skipmissing(data[!, col])
#         residual_col = residual_df[!, "Stock_$i"]
#         y_vec = Float64.(collect(raw_vals))
#         fit = y_vec - residual_col
#         fitted["Stock_$i"] = fit
#         actuals["Stock_$i"] = exp.(y_vec)
#     end
# end

# fitted_df = DataFrame(fitted)
# fitted_df.Date = date_range

# actual_df = DataFrame(actuals)
# actual_df.Date = date_range

# valid_rows = all.(eachrow(.!isnan.(select(fitted_df, Not(:Date)))))

# valid_fitted_df = fitted_df[valid_rows, :]
# valid_residual_df = residual_df[valid_rows, :]
# valid_actual_df = actual_df[valid_rows, :]

# valid_fitted_df = valid_fitted_df[10:end, :]
# valid_residual_df = valid_residual_df[10:end,:]
# valid_actual_df = valid_actual_df[10:end, :]



# #################################################################### Single Variable Modelling ################################################################################
# fit_matrix = Matrix(valid_fitted_df[:, Not(:Date)])
# X = Matrix(valid_residual_df[:, Not(:Date)])

# joint_matrix = hcat(

#     X[1:end-1,:], 
#     X[2:end, :]

# )


# var_dim = ncol(valid_residual_df) - 1

# SklarType_temporal_residuals = SklarDist{GaussianCopula, NTuple{2 * var_dim, Laplace}}

# # Transpose if needed, but wrap with Matrix to avoid Adjoint issues
# D = fit(SklarType_temporal_residuals, Matrix(joint_matrix'))

# SklarTypecross_section= SklarDist{GaussianCopula, NTuple{var_dim, Laplace}}
# D_cross = fit(SklarTypecross_section, X')

# data_dist = D_cross.m

# R = D.C.Σ

# R11 = R[1:var_dim,1:var_dim]
# R12 = R[1:var_dim,var_dim + 1: 2 * var_dim]
# R21 = R[var_dim + 1: 2*var_dim, 1:var_dim]
# R22 = R[var_dim + 1: 2*var_dim, var_dim + 1: 2*var_dim]

# omega = R11 - R12*inv(R22)*R21
# # Step 1: Force symmetry
# omega_sym = (omega + omega') / 2
# # Step 2: Add jitter (diagonal perturbation)
# jitter = 1e-10
# #Step 3: Add jitters for numerical stability
# omega_pd = omega_sym + jitter * I
# #Step 4: Compute the Mean
# B = R21*inv(R11)


# sample_dict = Dict()
# new_names = Symbol.("Stock_", 1:var_dim)


# for sample in 1:100

#     simulated_list = Dict()
#     simulated_levels = Dict()

#     C0 = GaussianCopula(R11)
#     X0 = rand(C0,1)

#     U0 = Vector{Float64}(undef, var_dim)
    
#     for dim in 1:var_dim
#         dist_data = data_dist[dim]                   # e.g., Laplace, Normal, etc.
#         #p = cdf(Normal(0,1), xt[dim])
#         q = quantile(dist_data, X0[dim])             # inverse transform
#         U0[dim] = q
#     end
    
#     simulated_list[0] = X0
#     simulated_levels[0] = U0

#     for t in 1: nrow(valid_residual_df) - 1
#         #μ = vec(B * simulated_list[t-1])  # ensures it's a 1D vector
#         #C_t1 = MvNormal(μ, omega_pd)
#         #vt = rand(C_t1,1)
#         C_t1 = GaussianCopula(omega_pd)
#         vt = rand(C_t1,1) + B * simulated_list[t-1]
#         uniform_sample = cdf.(Normal(0,1), vt)
#         #xt = vt + simulated_list[t-1] 
#         ut = Vector{Float64}(undef, var_dim)
        
#         for dim in 1: var_dim
#             dist_data = data_dist[dim]                   # e.g., Laplace, Normal, etc.
#             #p = cdf(Normal(0,1), xt[dim])
#             q = quantile(dist_data, uniform_sample[dim])             # inverse transform
#             ut[dim] = q
#         end
        
#         simulated_list[t] = uniform_sample
#         simulated_levels[t] = ut
#     end

#     # Convert to a DataFrame
#     rows = []

#     for t in 0: nrow(valid_residual_df) - 1
#         xt = vec(simulated_levels[t])           # Flatten column vector to row
#         push!(rows, xt')             # Combine time `t` with row data
#     end


#     gauss_sim = vcat(rows...)
#     gaussian_simulation_fit = exp.(gauss_sim + fit_matrix)


#     sample_dict[sample] = DataFrame(gaussian_simulation_fit, new_names)
#     sample_dict[sample].Date = valid_fitted_df.Date

# end

# for var in new_names
#     # Collect data for the current variable across all samples
#     variable_data = [sample_dict[sample][!, var] for sample in keys(sample_dict)]
    
#     # Convert the list of vectors into a matrix (samples x time points)
#     data_matrix = hcat(variable_data...)'
    
#     # Create a plot
#     p = plot(title = "Simulated Paths for $(var)", xlabel = "Time", ylabel = "Value")

#     for i in 1:size(data_matrix, 1)
#         plot!(p, data_matrix[i, :], alpha = 0.6)
#     end

#     # Create output path
#     Simulation_data_folder = joinpath(output_folder_path, "Simulated Data")

#     isdir(Simulation_data_folder) || mkpath(Simulation_data_folder)
    
#     plot!(p, valid_actual_df[!, var], color = RGBA(1, 0, 0, 0.3), linewidth = 2, label = "Original Data")

#     # Save the plot to the specified output path
#     savefig(p, joinpath(output_folder_path, "$(var)_simulated_paths.png"))

# end

