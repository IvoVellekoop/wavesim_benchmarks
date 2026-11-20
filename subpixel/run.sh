#!/bin/bash

# ---------------------------------------------------------------------------------
# # Scenario 1
# # loop over different FILM_START and FILM_END positions to generate simulation parameters. The "default" values for FILM_START and FILM_END are 4.6 and 5.3 respectively. In the looping, one of the two is varied with increment 0.05 while the other is kept fixed at its default value.
# # FILM_START is varied from 4.1 to 5.1 in increments of 0.05 while FILM_END is kept fixed at 5.3
# # FILM_END is varied from 4.8 to 5.8 in increments of 0.05 while FILM_START is kept fixed at 4.6
# # The FILENAME is adjusted accordingly to reflect the FILM_START and FILM_END values. For example, if FILM_START is 4.1 and FILM_END is 5.3, the FILENAME will be "logs/paper_410_530". If FILM_START is 4.6 and FILM_END is 5.8, the FILENAME will be "logs/paper_460_580".
# fs_default=4.6
# fs_start=4.1
# fs_end=5.1

# fe_default=5.3
# fe_start=4.8
# fe_end=5.8

# f_increment=0.05


# ---------------------------------------------------------------------------------
# # Scenario 2
# # Try looping over smaller range (basically over one voxel) with smaller increments (0.01)
# # Because the default film edges are essentially aligned, the staircase method performs well, even better than the other models at some ppws.
# fs_default=5.0
# fs_start=4.90
# fs_end=5.10

# fe_default=6.0
# fe_start=5.90
# fe_end=6.10

# f_increment=0.01

# ---------------------------------------------------------------------------------
# Scenario 3
fs_default=4.125
fs_start=4.00
fs_end=4.25

fe_default=5.375
fe_start=5.25
fe_end=5.50

f_increment=0.01

for film_start in $(seq $fs_start $f_increment $fs_end); do
    export FILENAME="paper_$(printf "%.0f" "$(echo "$film_start*100" | bc)")_$(printf "%.0f" "$(echo "$fe_default*100" | bc)")"
    export FILM_START="$film_start"
    export FILM_END="$fe_default"

    # print the current values of FILM_START, FILM_END, and FILENAME
    echo "FILM_START: $FILM_START, FILM_END: $FILM_END, FILENAME: $FILENAME"

    # run the Python scripts with the current values
    python subpixel/comparison_ppw_sweep.py
    python subpixel/plot_structure.py
    python subpixel/plot_ppw_sweep.py
done

for film_end in $(seq $fe_start $f_increment $fe_end); do
    export FILENAME="paper_$(printf "%.0f" "$(echo "$fs_default*100" | bc)")_$(printf "%.0f" "$(echo "$film_end*100" | bc)")"
    export FILM_START="$fs_default"
    export FILM_END="$film_end"

    # print the current values of FILM_START, FILM_END, and FILENAME
    echo "FILM_START: $FILM_START, FILM_END: $FILM_END, FILENAME: $FILENAME"

    # run the Python scripts with the current values
    python subpixel/comparison_ppw_sweep.py
    python subpixel/plot_structure.py
    python subpixel/plot_ppw_sweep.py
done

python subpixel/plot_ppw_sweep_band.py


# ---------------------------------------------------------------------------------
# Scenario 3a
sim_size=40

fs_start=19.00
fs_default=19.125
fs_end=19.25

fe_start=20.25
fe_default=20.375
fe_end=20.50

f_increment=0.01

for film_start in $(seq $fs_start $f_increment $fs_end); do
    export FILENAME="ppt_$(printf "%.0f" "$(echo "$film_start*1000" | bc)")_$(printf "%.0f" "$(echo "$fe_default*1000" | bc)")"
    export FILM_START="$film_start"
    export FILM_END="$fe_default"
    export SIM_SIZE="$sim_size"

    # print the current values of FILM_START, FILM_END, FILENAME, and SIM_SIZE
    echo "FILM_START: $FILM_START, FILM_END: $FILM_END, FILENAME: $FILENAME, SIM_SIZE: $SIM_SIZE"

    # run the Python scripts with the current values
    python subpixel/comparison_ppw_sweep.py
    python subpixel/plot_structure.py
    python subpixel/plot_ppw_sweep.py
done

for film_end in $(seq $fe_start $f_increment $fe_end); do
    export FILENAME="ppt_$(printf "%.0f" "$(echo "$fs_default*1000" | bc)")_$(printf "%.0f" "$(echo "$film_end*1000" | bc)")"
    export FILM_START="$fs_default"
    export FILM_END="$film_end"
    export SIM_SIZE="$sim_size"

    # print the current values of FILM_START, FILM_END, FILENAME, and SIM_SIZE
    echo "FILM_START: $FILM_START, FILM_END: $FILM_END, FILENAME: $FILENAME, SIM_SIZE: $SIM_SIZE"

    # run the Python scripts with the current values
    python subpixel/comparison_ppw_sweep.py
    python subpixel/plot_structure.py
    python subpixel/plot_ppw_sweep.py
done

python subpixel/plot_ppw_sweep_band.py


# =================================================================================
# =================================================================================
# # Scenario 4
# sim_size=100
# fs_start=40.310
# fs_default=40.312
# fs_end=40.314

# fe_start=45.585
# fe_default=45.587
# fe_end=45.589

# f_increment=0.001

# ---------------------------------------------------------------------------------
# # Scenario 5
# sim_size=10
# fs_start=4.1
# fs_default=4.312
# fs_end=4.5

# fe_start=5.4
# fe_default=5.587
# fe_end=5.8

# f_increment=0.001


# for film_start in $(seq $fs_start $f_increment $fs_end); do
#     export FILENAME="paper_$(printf "%.0f" "$(echo "$film_start*1000" | bc)")_$(printf "%.0f" "$(echo "$fe_default*1000" | bc)")"
#     export FILM_START="$film_start"
#     export FILM_END="$fe_default"
#     export SIM_SIZE="$sim_size"

#     # print the current values of FILM_START, FILM_END, and FILENAME
#     echo "FILM_START: $FILM_START, FILM_END: $FILM_END, FILENAME: $FILENAME, SIM_SIZE: $SIM_SIZE"

#     # run the Python scripts with the current values
#     python subpixel/comparison_ppw_sweep.py
#     python subpixel/plot_structure.py
#     python subpixel/plot_ppw_sweep.py
# done

# for film_end in $(seq $fe_start $f_increment $fe_end); do
#     export FILENAME="paper_$(printf "%.0f" "$(echo "$fs_default*1000" | bc)")_$(printf "%.0f" "$(echo "$film_end*1000" | bc)")"
#     export FILM_START="$fs_default"
#     export FILM_END="$film_end"
#     export SIM_SIZE="$sim_size"

#     # print the current values of FILM_START, FILM_END, and FILENAME
#     echo "FILM_START: $FILM_START, FILM_END: $FILM_END, FILENAME: $FILENAME, SIM_SIZE: $SIM_SIZE"

#     # run the Python scripts with the current values
#     python subpixel/comparison_ppw_sweep.py
#     python subpixel/plot_structure.py
#     python subpixel/plot_ppw_sweep.py
# done

# python subpixel/plot_ppw_sweep_band.py