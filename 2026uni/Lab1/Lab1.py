from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def read_spectrum(file_name):
    mes = []
    with Path(__file__).with_name(file_name).open() as f:
        for line in f:
            mes.append(float(line.strip()))
    return mes

#-------------------------------------------------------------------------------------------------------
#2.1. Μέτρηση του μαγνητικού πεδίου
#-------------------------------------------------------------------------------------------------------
I_21 = read_spectrum("I_21.txt")
B_21 = read_spectrum('B_21.txt')

plt.figure(figsize=(8,6))
plt.scatter(I_21,B_21,color='blue', label='B = f(I)')
coeffs, cov = np.polyfit(I_21, B_21, 1, cov=True)
f_slope, f_intercept = coeffs
slope_err, intercept_err = np.sqrt(np.diag(cov))
print(f'{slope_err}   {intercept_err}')
plt.plot(I_21, f_slope * np.asarray(I_21) + f_intercept, color='red', linestyle='--',label='Best fit')
plt.text(0.2, 0.85, f'y = {f_slope:.2f}x ± {slope_err:.2f} {f_intercept:.2f} ± {intercept_err:.3f}',
        transform=plt.gca().transAxes, va='top',fontsize=12)
plt.xlabel('I (Ampere)')
plt.ylabel('B (mT)')
plt.grid(True, alpha=0.4)
plt.legend()
plt.savefig(Path(__file__).with_name('B = f(I) 2.1.png'),dpi=400)

theo_slope = (4/5)**(3/2)*130*1.257*10**(-6)*(1/150)*10**6
print(f'Theoretical Slope: {theo_slope:.2f} Measured Slope: {f_slope:.2f} ± {slope_err:.2f}')

#-------------------------------------------------------------------------------------------------------
#2.2. Μέτρηση της ακτίνας r της κυκλικής τροχιάς
#-------------------------------------------------------------------------------------------------------
V = [100,126,152,174,200,224,251,275,300]
A100 = [0.603,0.7,0.8,0.899]
A126 = [0.702,0.801,0.905,1]
A152 = [0.696,0.798,0.898,1]
A174 = [0.798,0.902,1.002]
A200 = [0.801,0.9,1.002]
A224 = [0.899,1.005]
A251 = [0.91,1.002]
A275 = 1.001
A300 = 1

B100 = [i*f_slope + f_intercept for i in A100]
B126 = [i*f_slope + f_intercept for i in A126]
B152 = [i*f_slope + f_intercept for i in A152]
B174 = [i*f_slope + f_intercept for i in A174]
B200 = [i*f_slope + f_intercept for i in A200]
B224 = [i*f_slope + f_intercept for i in A224]
B251 = [i*f_slope + f_intercept for i in A251]
B275 = A275*f_slope + f_intercept
B300 = A300*f_slope + f_intercept

R100 = [5.35,4.675,4,3.675]
R126 = [5.275,4.55,4.075,3.75]
R152 = [5.7,5.075,4.55,4.15]
R174 = [5.275,4.725,4.575]
R200 = [5.875,5.425,5.05]
R224 = [5.6,5.225]
R251 = [5.8,5.4]
R275 = 5.45
R300 = 5.55

BR100 = np.average([(i*j*10**-5)**2 for i,j in zip(B100,R100)])
BR126 = np.average([(i*j*10**-5)**2 for i,j in zip(B126,R126)])
BR152 = np.average([(i*j*10**-5)**2 for i,j in zip(B152,R152)])
BR174 = np.average([(i*j*10**-5)**2 for i,j in zip(B174,R174)])
BR200 = np.average([(i*j*10**-5)**2 for i,j in zip(B200,R200)])
BR224 = np.average([(i*j*10**-5)**2 for i,j in zip(B224,R224)])
BR251 = np.average([(i*j*10**-5)**2 for i,j in zip(B251,R251)])
BR275 = (R275*B275*10**-5)**2
BR300 = (R300*B300*10**-5)**2

BR2 = [BR100,BR126,BR152,BR174,BR200,BR224,BR251,BR275,BR300]

plt.figure(figsize=(8,6))
plt.scatter(BR2,V,color='blue', label='V = f(<(Br)$^2$>)')
coeffs, cov = np.polyfit(BR2, V, 1, cov=True)
slope, intercept = coeffs
slope_err, intercept_err = np.sqrt(np.diag(cov))
print(f'\n{slope_err}   {intercept_err}\n')
print(f'\n{slope}       {intercept}\n')
plt.plot(BR2, slope * np.asarray(BR2) + intercept, color='red', linestyle='--',label='Best fit')
plt.text(BR2[2], 125,
         rf'$y = ({slope*1e-11:.3f} \pm {slope_err*1e-11:.3f})\times10^{{11}}\,x'
         rf' + ({intercept:.2f} \pm {intercept_err:.2f})$',
         va='top', fontsize=12)
plt.ylabel('Voltage (V)')
plt.xlabel('Magnetic Field (T)')
plt.grid(True, alpha=0.4)
plt.legend()
plt.savefig(Path(__file__).with_name('BR^2 vs V.png'),dpi=400)

print(f'Theoretical e/m = 1.7586 * 10^11 Cb/kg   Measured e/m = {10**-11*2*slope:.4f} * 10^11 Cb/kg')







print('\nfin\n')