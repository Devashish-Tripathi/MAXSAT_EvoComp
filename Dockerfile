FROM pklehre/ec2025-lab2
ADD dxt563.py /bin

# RUN apt-get update
# RUN apt-get -y install python-numpy

CMD ["-username", "dxt563", "-submission", "python3 /bin/dxt563.py"]
