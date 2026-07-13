
#
# this is the base version, 
# it changes the LO frequency, takes 1 minute (or user defined) averaged spectrum, save to file, then repeat
#
# update 2025.10.13, add function to control VALON LO through /dev/ttyUSB0
#  attention: must sudo chmod a+rw /dev/ttyUSB0 before data taking
#
# update 2025.11.03, communicate with R&S 5 times to set LO frequency
# update 2025.12.16, daq02, default LO Valon
# update 2025.12.16, 
#  before: board_spectrum always gets 1second data, the average 60 in CPU
#  now: N = 10000, 60*N as direct input to board_spectrum, 
#       everything done at FPGA, no more average in CPU
#
# update 2025.12.17
#    LO 18.5GHz for CB200 Christmas 2025 run
# update 2025.12.18
#    after every 60 seconds, scp the npz file to mmlab@10.16.1.46
# update 2025.12.31
#   labpc not stable, not copy spec
# update 2026.01.07
#    fix LO to 18.5GHz by hand, no F hopping, take data till 2026.01.15


import sys
if len(sys.argv) != 2:
    print("Usage: daq_mppmu_alone.py <N_per_file>")
    exit(-1)

# running steps
# ---> manually set LO to 18dBm
# function collect_spectra(N_per_file) has following 4 steps
# 1, frequency hopping,
# 2, take N_per_file APS, average, 
# 3, take 32768 adc samples (function get_data_adc())
# 4, save Frequency axis, averaged APS, one time-domain spectrum and hopped LO frequency to one npz file
# loop over collect_spectra() (steps 1 to 4) forever
#
# here N_per_file means N averaged power spectrum saved to file (N*1.067second if no deadtime)
# N=40 is roughly 1 minute, N=400 roughly 10 minutes
#
# sampling rate 4.9152GHz, 
# fixed 2**19=524288 samples, 0.1067ms, #Res BW = 9.375kHz
# function chain.get_data_acc(N) where N = 10000
# output: averaged power spectrum (APS) in unit V**2, averaged over 10000x spectra, covers time 1.067second
#

sys.path.append('../jupyter_notebooks/fermilab/soft')
# 2025.10.27.test mppmu bitstream with systemclock reduced by factor 2
# change this line and following line to load the corresponding bitstream
#sys.path.append('../jupyter_notebooks/mppmu/soft')


#
#sys.path.append('../RxLab-Instruments')

from top import *
from helpers import *

import time
import os
import shutil

from serial.tools import list_ports
import serial

import numpy as np
import matplotlib.pyplot as plt
from numpy.fft import fft, fftshift
import socket
import scipy.ndimage as scp

import pyvisa
from pyvisa.errors import VisaIOError
from socket import socket, AF_INET, SOCK_STREAM
print('Using pyvisa ',pyvisa.__version__)

# 2025.12.19: following is for scp to server
import paramiko
# Configuration to mmlab@gelab-pc02.labor.mpp.mpg.de
host = "10.16.1.46"
user = "mmlab"
password = "ep4ever" # Or use SSH keys

# center frequency for the LO
freq_center = 18.5
#freq_center = 18.2

# How many averages to take at one time, 1.067second
N = 10000

# roughly how many bins to shift the LO in each direction
shift_size = 1000

# sets the start time
start_time = time.time()

#if not (os.path.exists("~/data/long_term_spec")):
    #os.mkdir("~/data/long_term_spec")

# Load bitstream with custom overlay
soc = TopSoc('../jupyter_notebooks/fermilab/bread_real.bit', force_init_clks=True)
# 
# 2025.10.27.test mppmu bitstream with systemclock reduced by factor 2
#soc = TopSoc('../jupyter_notebooks/mppmu/mppmu_bitstream.bit', force_init_clks=True)
print(soc)

# define dual chain
chain = DualChain(soc,soc['analysis'][0],soc['synthesis'][0])
#
# code to get a raw spectrum from the board, 10000 acc is 1.067 second
# output Y is averaged amplitude square 
# (unit Voltage sqaure, averaged over input integer), not divided by R yet
# soc.FFT_N = 32768, x (or Y) length is 262144, why 
#
def board_spectrum(number_of_specs):
    x = chain.get_data_acc(number_of_specs)
    x = x*(0.5/2**15)**2
    # Scale by FFT length. do NOT understand here
    x = x/(soc.FFT_N)**2
    # Spectrum.
    Y = fftshift(x)
    return Y

# getting some data to get the frequency axis, bin size, bins per GHz
# the output of get_data_acc is the averaged amplitude-square
# here len(F)=524288, F[0]=0, F[524287] = 4.9152GHz = 4915.2MHz
# chain.fs = 4.9152GHz, 
# bins_per_GHz = 524288/4.9152 = 106666.7
# bin_size = 9.375kHz = 9375Hz
Y = board_spectrum(N)
F = np.linspace(0,chain.fs,len(Y))
bins_per_GHz = len(F)/((F[len(F) - 1] - F[0])/1000.) # bins/GHz
bin_size = np.mean(np.diff(F))*1e6 # unit Hz

# a function to draw the number of bins we shift by from a Gaussian distribution. 
# Here the input value is the number of bins you want to correspond to 3 standard deviations 
# since that will contain pretty much all of the data.
# normally 1000 is used, output unit Hz
def gauss_shift_sample(nbins):
    return np.round(np.random.normal(scale = nbins/3))*bin_size

# a global counter for the number of samples
counter = 0

#impedance of SMA
R = 50

# initializes an array with one entry for each bin. We will use this to sum up all of the data
avg_sum  = np.zeros(len(chain.get_data_acc(int(10))), dtype=np.double)

# find low frequency rfi (this function is moved offline, online, no masking any more)

def set_rohdeschwarz_lo_freq(freq):
    rm = pyvisa.ResourceManager('@py')
    #sg = rm.open_resource('TCPIP::192.168.99.62')
    #sg.read_termination = '\n'
    #sg.write_termination = '\n'
    #print('Connection established to ',sg.query('*IDN?'))
    #print('MAC Address ',sg.query(':SYST:COMM:NETW:MACaddress?'))
    #sg.write('FREQ 19.5GHZ')
    #sg.write('POW 15DBM')
    #sg.write('OUTP ON')

    max_retries = 5
    for attempt in range(max_retries):
        try:
            # Open the instrument
            sg = rm.open_resource('TCPIP::192.168.99.62')
            sg.read_termination = '\n'
            sg.write_termination = '\n'
            # example query
            print('Connection established to ',sg.query('*IDN?'))
            # set frequency
            sg.write('FREQ {}GHZ'.format(str(freq)))
            print('Frequency ',sg.query('FREQ?'))
            print('Power ',sg.query('POW?'), 'dBm')
            print('Status ',sg.query('OUTP?'))
            # If successful, break the loop
            break
        except VisaIOError as e:
            print(f"Attempt {attempt + 1} failed with I/O error: {e}")
            if attempt < max_retries - 1:
               print("Waiting 1 second and retrying...")
               time.sleep(1)
            else:
               print("Max retries reached. Could not communicate with the instrument.")

    sg.close()

def set_keysight_lo_freq(freq):
    rm = pyvisa.ResourceManager('@py')
    sg = rm.open_resource('TCPIP::192.168.99.64')
    sg.read_termination = '\n'
    sg.write_termination = '\n'
    print('Connection established to ',sg.query('*IDN?'))
    sg.write('FREQ {} GHZ'.format(str(freq)))
    #sg.write('POW:AMPL 15 dBm')
    #sg.write('OUTP ON')
    print('Frequency ',sg.query('FREQ:CW?'))
    print('Power ',sg.query('POW:AMPL?'), 'dBm')
    print('Status ',sg.query('OUTP?'))
    sg.close()

#
# following are functions to open serial port and control VALON synthesizer
#
ser = None  # Declare ser as a global variable

def open_serial_port(port_name='/dev/ttyUSB0', baud_rate=9600, timeout=1.0):
    global ser
    try:
        ser = serial.Serial(port_name, baud_rate, timeout=timeout)
        ser.setDTR(False)
        ser.flushInput()
        ser.setDTR(True)
        print(f"Serial port {port_name} opened successfully.")
        time.sleep(1.0)
    except serial.SerialException as e:
        print(f"Error opening serial port: {e}")

def close_serial_port():
    global ser
    if ser and ser.is_open:
        ser.close()

#This function sends a command via the serial port specified as an argument in the function call
def send_command(command, delay=0.1):
    global ser
    try:
        # Clear the input buffer
        ser.reset_input_buffer()

        # Send the command with a carriage return
        command_with_cr = f"{command}\r"
        ser.write(command_with_cr.encode())

        # Introduce a delay before reading the response
        time.sleep(delay)

        # Read the response with a timeout
        response_bytes = ser.read(1024)  # Adjust the buffer size as needed

        # Decode and print the response
        response = response_bytes.decode().strip()
        print(f"Response from device: {response}")
    except serial.SerialException as e:
        print(f"Error communicating with the device: {e}")

#
# following are commands to open serial ports and set power to 15dBm
# these should be commented out if VALON is NOT used
#
open_serial_port()
send_command("STAT\r")
send_command("ID\r")
send_command("PoWeR?\r")
send_command("Frequency\r")
# swith on power
send_command("POWER 15\r")
send_command("Frequency 18.5 GHz\r")
send_command("OEN 1\r")
send_command("PDN 1\r")

# a function called to get data to store in a single file for a single antenna position
# NOTICE: num_avg is roughly the number of seconds to collect data
def collect_spectra(num_avg):
    global counter
    global avg_sum
    global conn

    # an array to store shifted LO and number of bins
    all_shifts = np.zeros(3)

    # frequency hopping
    # ---> following is without hopping
    #shift = 0
    #freq = freq_center

    # ---> calculate the LO shift (in GHz)
    shift = (1e-9)*gauss_shift_sample(shift_size)
    freq = freq_center + shift

    send_command('Frequency {} GHz\r'.format(str(freq)))
    #set_rohdeschwarz_lo_freq(freq)
    #set_keysight_lo_freq(freq)

    bins_shift = int(np.round(shift*bins_per_GHz))
    all_shifts[0] = freq*1.0e9
    all_shifts[1] = bins_shift
    print('shifted bins ', bins_shift)

    # take data
    # calculate current run time
    run_time = time.time() - start_time

    # collect 10k*num_avg spectra from the board (averaged together)
    Y = board_spectrum(num_avg*10000)

    counter+=1

        # An attempt to make a nice function to print how many averages have been taken, but it doesn't look nice sometimes and I haven't had time to fix it.
    print("                                                            ", end='\r')
    print(counter, end='\r')

    # calculate the average spectrum from the sum. Also convert squared voltage to mW power
    spec = Y/(2*R*1e-3)
    print("saving file", end='\r')

    # get one time-domain spectrum and save, 
    #[xi,xq] = chain.get_data_adc()
    #x_time = xi + 1j*xq
    #x_time = x_time*0.5/2**15

    # saves file as a compressed npz file. 
    # It contains a frequency axis, power axis, list of LO shift positions, and a list of masked bins
    all_shifts[2] = run_time
    curtime = time.strftime("%Y-%m-%dT%H%M%S")
    filename = curtime + ".npz"
    #np.savez("/home/xilinx/data/long_term_spec/" + filename, F = F, spec = spec, all_shifts=all_shifts, x_time = x_time)
    np.savez("/home/xilinx/data/long_term_spec/" + filename, F = F, spec = spec, all_shifts=all_shifts)
    save_file = False

    # resets average
    #avg_sum = np.zeros(len(chain.get_data_acc(int(soc.FFT_N))), dtype=np.double)
    avg_sum = np.zeros(len(chain.get_data_acc(int(10))), dtype=np.double)
    return filename

while True:
    try:
        n_spectra = int(sys.argv[1])
        print(f"Loading {n_spectra} spectra\n")

        #change the first argument to change how many runs
        #before you save
        filename = collect_spectra(n_spectra)
        print(f"{n_spectra} spectra averaged and saved to {filename} \n")
        #
        # 1. Setup SSH and SFTP
        #transport = paramiko.Transport((host, 22))
        #transport.connect(username=user, password=password)
        #sftp = paramiko.SFTPClient.from_transport(transport)
        # 2. Upload the file
        #sftp.put('/home/xilinx/data/long_term_spec/'+filename, '/local/scratch/cb200_mppmu_christmas2025/sync_data_daq02/'+filename)
        # 3. Close
        #sftp.close()
        #transport.close()
        #print("Upload complete via SFTP!")

    except KeyboardInterrupt:
        print("keyboard interruption stop")
        break 
    #except:
        #print("Something failed... Reconnecting...")
        #conn.close()
        #connect()

#conn.close()
#s.close()
