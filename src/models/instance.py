class Instance():
    '''
    加载数据实例
    '''
    def __init__(self, file_path):
        self.file_path = file_path
        self.num_jobs = 0
        self.num_machines = 0
        self.jobs = [] # jobs[job_id][op_id] = [(machine_id, time), ...]
        self.num_ops_per_job = [] # 每个工件的工序数
        self.total_ops = 0
        self._parse_file()

    def _parse_file(self):
        with open(self.file_path, 'r') as f:
            lines = [line.strip() for line in f if line.strip()]

        # 第一行：工件数 机器数 [其他忽略]
        header = lines[0].split()
        self.num_jobs = int(header[0])
        self.num_machines = int(header[1])

        # 接下来的每一行对应一个工件
        for j in range(self.num_jobs):
            parts = list(map(int, lines[j+1].split()))
            num_ops = parts[0]  # 第一个数字是该工件的工序数
            self.num_ops_per_job.append(num_ops)

            job_ops = []
            ids = 1 # 当前读取位置
            for _ in range(num_ops):
                num_machines = parts[ids]
                ids += 1
                op_machines = []
                for _ in range(num_machines):
                    machine_id = parts[ids] - 1 # 转为 0-based
                    process_time = parts[ids + 1]
                    op_machines.append((machine_id, process_time))
                    ids += 2
                job_ops.append(op_machines)
            self.jobs.append(job_ops)

        self.total_ops = sum(self.num_ops_per_job)

    # def is_machine_valid(self, jobs_id, op_id, machine):
    #     return machine in [m[0] for m in self.jobs[jobs_id][op_id]]