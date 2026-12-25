import os
import json
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from collections import defaultdict
import logging
from typing import Dict, List, Any

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class TargetDistributionAnalyzer:
    def __init__(self, feature_dir):
        """
        Initialize analyzer

        Args:
            feature_dir: Feature file directory
        """
        self.feature_dir = feature_dir
        self.targets = [
            'next_days_log_return',
            'next_1d_buy_timing',
            'next_1d_rank_score',
            'sector_strength',
            'excess_log_return_over_sectors',
            'market_positive_log_return_ratio_2d',
            'max_drawdown'
        ]

        # Store all target data
        self.target_data = defaultdict(list)

        # Store statistics
        self.stats = {}

        # Set plot style
        try:
            # Try different style names
            available_styles = plt.style.available
            if 'seaborn-v0_8-whitegrid' in available_styles:
                plt.style.use('seaborn-v0_8-whitegrid')
            elif 'seaborn-whitegrid' in available_styles:
                plt.style.use('seaborn-whitegrid')
            elif 'seaborn' in available_styles:
                plt.style.use('seaborn')
            else:
                plt.style.use('default')
                sns.set_style("whitegrid")
        except:
            plt.style.use('default')
            sns.set_style("whitegrid")

    def load_data(self, sample_limit=None, date_range=None):
        """
        Load target data

        Args:
            sample_limit: Limit number of samples to load (for quick testing)
            date_range: Date range, format like ('20220101', '20221231')
        """
        logger.info("Starting data loading...")

        # Get all feature files
        pattern = os.path.join(self.feature_dir, "train_targets_*.jsonl")
        all_files = sorted(glob.glob(pattern))

        if not all_files:
            logger.error(f"No train_targets_*.jsonl files found in directory {self.feature_dir}")
            logger.info(f"Directory contents: {os.listdir(self.feature_dir)[:10]}...")
            return

        if date_range:
            start_date, end_date = date_range
            filtered_files = []
            for file_path in all_files:
                file_name = os.path.basename(file_path)
                date_str = file_name.split('_')[-1].split('.')[0]
                if start_date <= date_str <= end_date:
                    filtered_files.append(file_path)
            all_files = filtered_files

        logger.info(f"Found {len(all_files)} feature files")

        total_samples = 0
        files_processed = 0

        for file_idx, file_path in enumerate(all_files):
            if sample_limit and total_samples >= sample_limit:
                break

            file_name = os.path.basename(file_path)
            date_str = file_name.split('_')[-1].split('.')[0]

            # Print progress every 10 files
            if file_idx % 10 == 0:
                logger.info(f"Processing file {file_idx + 1}/{len(all_files)}: {date_str}")

            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    file_samples = 0
                    for line in f:
                        if sample_limit and total_samples >= sample_limit:
                            break

                        if line.strip():
                            try:
                                sample = json.loads(line.strip())
                                targets = sample.get('targets', {})

                                # Collect all target values
                                for target_name in self.targets:
                                    if target_name in targets:
                                        value = targets[target_name]
                                        if isinstance(value, (int, float)):
                                            self.target_data[target_name].append(value)

                                total_samples += 1
                                file_samples += 1

                            except Exception as e:
                                # Skip lines with parsing errors
                                continue

                    files_processed += 1
                    if file_samples > 0 and file_idx % 10 == 0:
                        logger.debug(f"  File {date_str} has {file_samples} samples")

            except Exception as e:
                logger.warning(f"Error reading file {file_path}: {e}")
                continue

        logger.info(f"Data loading complete, processed {files_processed} files, {total_samples} samples")

        # Convert data to numpy arrays
        for target_name in self.targets:
            if self.target_data[target_name]:
                self.target_data[target_name] = np.array(self.target_data[target_name])
                logger.info(f"Target '{target_name}' has {len(self.target_data[target_name])} valid values")
            else:
                logger.warning(f"Target '{target_name}' has no data")

    def calculate_statistics(self):
        """Calculate statistics for each target"""
        logger.info("Calculating statistics...")

        for target_name in self.targets:
            if len(self.target_data[target_name]) == 0:
                logger.warning(f"Target '{target_name}' has no data, skipping statistics")
                self.stats[target_name] = {}
                continue

            data = self.target_data[target_name]

            try:
                stats_info = {
                    'count': len(data),
                    'mean': float(np.mean(data)),
                    'std': float(np.std(data)),
                    'min': float(np.min(data)),
                    'max': float(np.max(data)),
                    'median': float(np.median(data)),
                    'q1': float(np.percentile(data, 25)),
                    'q3': float(np.percentile(data, 75)),
                    'iqr': float(np.percentile(data, 75) - np.percentile(data, 25)),
                }

                # Calculate skewness and kurtosis (need enough data)
                if len(data) > 1:
                    try:
                        stats_info['skewness'] = float(stats.skew(data))
                    except:
                        stats_info['skewness'] = 0.0

                    try:
                        stats_info['kurtosis'] = float(stats.kurtosis(data))
                    except:
                        stats_info['kurtosis'] = 0.0
                else:
                    stats_info['skewness'] = 0.0
                    stats_info['kurtosis'] = 0.0

                # Calculate specific percentiles
                for percentile in [1, 5, 10, 25, 50, 75, 90, 95, 99]:
                    try:
                        stats_info[f'p{percentile}'] = float(np.percentile(data, percentile))
                    except:
                        stats_info[f'p{percentile}'] = 0.0

                # Calculate distribution in 0-1 range
                in_range_0_1 = np.sum((data >= 0) & (data <= 1))
                stats_info['in_range_0_1'] = int(in_range_0_1)
                stats_info['in_range_0_1_pct'] = float(in_range_0_1 / len(data) * 100) if len(data) > 0 else 0.0

                # Calculate category distribution (for 0-1 range targets)
                if target_name in ['next_1d_buy_timing', 'next_1d_rank_score'] and len(data) > 0:
                    try:
                        bins = 10
                        hist, bin_edges = np.histogram(data, bins=bins, range=(0, 1))
                        stats_info['histogram'] = {
                            'counts': hist.tolist(),
                            'edges': bin_edges.tolist(),
                            'bins': bins
                        }
                    except:
                        stats_info['histogram'] = {}

            except Exception as e:
                logger.error(f"Error calculating statistics for target '{target_name}': {e}")
                stats_info = {}

            self.stats[target_name] = stats_info

        return self.stats

    def plot_distributions(self, save_dir='./analysis_results'):
        """Plot target distributions"""
        os.makedirs(save_dir, exist_ok=True)

        # Calculate how many subplots needed (only plot targets with data)
        valid_targets = [t for t in self.targets if len(self.target_data[t]) > 0]
        if not valid_targets:
            logger.warning("No valid data to plot distributions")
            return

        n_targets = len(valid_targets)

        # Create subplot grid
        fig = plt.figure(figsize=(20, 5 * ((n_targets + 1) // 2)))

        for i, target_name in enumerate(valid_targets, 1):
            data = self.target_data[target_name]
            stats_info = self.stats.get(target_name, {})

            # Main distribution plot
            ax1 = plt.subplot((n_targets + 1) // 2, 4, i * 2 - 1)

            try:
                # Plot histogram and density
                n, bins, patches = ax1.hist(data, bins=50, alpha=0.7, density=True,
                                            color='skyblue', edgecolor='black')

                # Add KDE curve
                try:
                    from scipy.stats import gaussian_kde
                    kde = gaussian_kde(data)
                    x_range = np.linspace(np.min(data), np.max(data), 1000)
                    ax1.plot(x_range, kde(x_range), 'r-', linewidth=2, label='KDE')
                except:
                    pass

            except Exception as e:
                logger.error(f"Error plotting histogram for {target_name}: {e}")

            ax1.set_xlabel('Value')
            ax1.set_ylabel('Density')
            ax1.set_title(f'{target_name} Distribution')
            ax1.grid(True, alpha=0.3)
            ax1.legend()

            # Box plot
            ax2 = plt.subplot((n_targets + 1) // 2, 4, i * 2)
            try:
                bp = ax2.boxplot(data, vert=True, patch_artist=True,
                                 boxprops=dict(facecolor='lightblue'))

                # Mark number of outliers on box plot
                q1 = stats_info.get('q1', np.percentile(data, 25) if len(data) > 0 else 0)
                q3 = stats_info.get('q3', np.percentile(data, 75) if len(data) > 0 else 0)
                iqr = q3 - q1
                lower_bound = q1 - 1.5 * iqr
                upper_bound = q3 + 1.5 * iqr
                outliers = np.sum((data < lower_bound) | (data > upper_bound))
                ax2.text(0.5, 0.95, f'Outliers: {outliers}',
                         transform=ax2.transAxes, ha='center', fontsize=9,
                         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
            except Exception as e:
                logger.error(f"Error plotting box plot for {target_name}: {e}")

            ax2.set_ylabel('Value')
            ax2.set_title(f'{target_name} Box Plot')
            ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        output_path = os.path.join(save_dir, 'all_targets_distributions.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved distribution plots to: {output_path}")
        plt.close(fig)

    def plot_qq_plots(self, save_dir='./analysis_results'):
        """Plot QQ plots to check normality"""
        os.makedirs(save_dir, exist_ok=True)

        valid_targets = [t for t in self.targets if len(self.target_data[t]) > 0]
        if not valid_targets:
            logger.warning("No valid data to plot QQ plots")
            return

        n_targets = len(valid_targets)
        n_cols = 3
        n_rows = (n_targets + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))

        # If only one target, axes might not be an array
        if n_targets == 1:
            axes = np.array([axes])
        elif n_rows == 1:
            axes = axes.reshape(1, -1)

        for i, target_name in enumerate(valid_targets):
            row = i // n_cols
            col = i % n_cols

            if row < n_rows and col < n_cols:
                data = self.target_data[target_name]
                ax = axes[row, col] if n_rows > 1 else axes[col]

                try:
                    # Plot QQ plot
                    stats.probplot(data, dist="norm", plot=ax)
                    ax.set_title(f'{target_name} QQ Plot')
                    ax.grid(True, alpha=0.3)

                    # Calculate Shapiro-Wilk test (only first 5000 samples for speed)
                    test_data = data[:5000] if len(data) > 5000 else data
                    if len(test_data) >= 3 and len(test_data) <= 5000:
                        try:
                            from scipy.stats import shapiro
                            stat, p_value = shapiro(test_data)
                            ax.text(0.05, 0.95, f'Shapiro-Wilk: p={p_value:.3e}',
                                    transform=ax.transAxes, fontsize=8,
                                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
                        except:
                            pass
                except Exception as e:
                    logger.error(f"Error plotting QQ plot for {target_name}: {e}")
                    ax.set_title(f'{target_name} (Plot Failed)')

        # Hide extra subplots
        for i in range(len(valid_targets), n_rows * n_cols):
            row = i // n_cols
            col = i % n_cols
            if row < n_rows and col < n_cols:
                axes[row, col].set_visible(False) if n_rows > 1 else axes[col].set_visible(False)

        plt.tight_layout()
        output_path = os.path.join(save_dir, 'qq_plots.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved QQ plots to: {output_path}")
        plt.close(fig)

    def plot_correlation_matrix(self, save_dir='./analysis_results'):
        """Plot correlation matrix between targets"""
        os.makedirs(save_dir, exist_ok=True)

        # Create dataframe
        data_dict = {}
        for target_name in self.targets:
            if len(self.target_data[target_name]) > 0:
                data_dict[target_name] = self.target_data[target_name]

        if len(data_dict) < 2:
            logger.warning("Not enough target data to calculate correlation")
            return

        # Ensure all arrays have same length (take minimum)
        min_len = min([len(arr) for arr in data_dict.values()])
        for target_name in data_dict:
            data_dict[target_name] = data_dict[target_name][:min_len]

        df = pd.DataFrame(data_dict)

        # Calculate correlation matrix
        try:
            corr_matrix = df.corr()

            # Plot heatmap
            plt.figure(figsize=(12, 10))

            # Create mask for upper triangle
            mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

            # Plot heatmap
            sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f',
                        cmap='coolwarm', center=0, square=True, linewidths=0.5,
                        cbar_kws={"shrink": 0.8})

            plt.title('Target Variables Correlation Matrix', fontsize=16, pad=20)
            plt.tight_layout()
            output_path = os.path.join(save_dir, 'correlation_matrix.png')
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved correlation matrix to: {output_path}")
            plt.close()

            # Return correlation matrix
            return corr_matrix
        except Exception as e:
            logger.error(f"Error calculating correlation matrix: {e}")
            return None

    def plot_scatter_pairs(self, save_dir='./analysis_results'):
        """Plot scatter plot matrix between targets"""
        os.makedirs(save_dir, exist_ok=True)

        # Select first 4 targets with data for scatter matrix
        selected_targets = [t for t in self.targets if len(self.target_data[t]) > 0][:4]

        if len(selected_targets) < 2:
            logger.warning("Not enough target data to plot scatter matrix")
            return

        # Create dataframe
        data_dict = {}
        for target_name in selected_targets:
            # Limit to 5000 samples for speed
            sample_size = min(5000, len(self.target_data[target_name]))
            data_dict[target_name] = self.target_data[target_name][:sample_size]

        # Ensure all arrays have same length
        min_len = min([len(arr) for arr in data_dict.values()])
        for target_name in data_dict:
            data_dict[target_name] = data_dict[target_name][:min_len]

        df = pd.DataFrame(data_dict)

        try:
            # Plot scatter matrix
            g = sns.PairGrid(df, diag_sharey=False)
            g.map_upper(sns.scatterplot, s=10, alpha=0.3)
            g.map_lower(sns.kdeplot, fill=True, cmap='Blues')
            g.map_diag(sns.histplot, kde=True, bins=30)

            plt.suptitle('Target Variables Scatter Matrix', fontsize=16, y=1.02)
            plt.tight_layout()
            output_path = os.path.join(save_dir, 'scatter_matrix.png')
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved scatter matrix to: {output_path}")
            plt.close()
        except Exception as e:
            logger.error(f"Error plotting scatter matrix: {e}")

    def plot_time_series_analysis(self, save_dir='./analysis_results'):
        """Plot target changes over time (if data contains date info)"""
        os.makedirs(save_dir, exist_ok=True)

        logger.info("Starting time series analysis...")

        # Collect target statistics per file
        date_stats = defaultdict(list)
        dates = []

        pattern = os.path.join(self.feature_dir, "train_targets_*.jsonl")
        all_files = sorted(glob.glob(pattern))[:50]  # Only analyze first 50 files to avoid overload

        if not all_files:
            logger.warning("No feature files found")
            return

        for file_path in all_files:
            file_name = os.path.basename(file_path)
            date_str = file_name.split('_')[-1].split('.')[0]
            dates.append(date_str)

            target_values_in_file = defaultdict(list)

            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        if line.strip():
                            try:
                                sample = json.loads(line.strip())
                                targets = sample.get('targets', {})

                                for target_name in self.targets:
                                    if target_name in targets:
                                        value = targets[target_name]
                                        if isinstance(value, (int, float)):
                                            target_values_in_file[target_name].append(value)

                            except Exception as e:
                                continue
            except Exception as e:
                logger.warning(f"Error reading file {file_path}: {e}")
                continue

            # Calculate daily average for each target
            for target_name in self.targets:
                if target_values_in_file[target_name]:
                    date_stats[target_name].append(np.mean(target_values_in_file[target_name]))
                else:
                    date_stats[target_name].append(np.nan)

        if not dates:
            logger.warning("No date data found")
            return

        # Plot time series
        valid_targets = [t for t in self.targets if t in date_stats and not all(np.isnan(date_stats[t]))]
        if not valid_targets:
            logger.warning("No valid time series data")
            return

        n_targets = len(valid_targets)
        n_cols = 2
        n_rows = (n_targets + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(8 * n_cols, 4 * n_rows))

        # Handle subplot array
        if n_targets == 1:
            axes = np.array([axes])
        elif n_rows == 1:
            axes = axes.reshape(1, -1)

        for i, target_name in enumerate(valid_targets):
            row = i // n_cols
            col = i % n_cols

            if row < n_rows and col < n_cols:
                ax = axes[row, col] if n_rows > 1 else axes[col]
                values = date_stats[target_name]

                # Remove NaN values
                valid_indices = [j for j, v in enumerate(values) if not np.isnan(v)]
                if valid_indices:
                    valid_dates = [dates[j] for j in valid_indices]
                    valid_values = [values[j] for j in valid_indices]

                    try:
                        ax.plot(range(len(valid_dates)), valid_values,
                                marker='o', markersize=3, linewidth=1.5, alpha=0.7)
                        ax.set_title(f'{target_name} Over Time')
                        ax.set_xlabel('Date Index')
                        ax.set_ylabel('Mean Value')
                        ax.grid(True, alpha=0.3)

                        # Mark every 10th date
                        if len(valid_dates) > 10:
                            step = max(1, len(valid_dates) // 10)
                            xticks = list(range(0, len(valid_dates), step))
                            xtick_labels = [valid_dates[i] for i in xticks]
                            ax.set_xticks(xticks)
                            ax.set_xticklabels(xtick_labels, rotation=45, ha='right')
                    except Exception as e:
                        logger.error(f"Error plotting time series for {target_name}: {e}")
                        ax.set_title(f'{target_name} (Plot Failed)')

        # Hide extra subplots
        for i in range(len(valid_targets), n_rows * n_cols):
            row = i // n_cols
            col = i % n_cols
            if row < n_rows and col < n_cols:
                axes[row, col].set_visible(False) if n_rows > 1 else axes[col].set_visible(False)

        plt.suptitle('Target Variables Time Series Analysis', fontsize=16, y=1.02)
        plt.tight_layout()
        output_path = os.path.join(save_dir, 'time_series_analysis.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved time series analysis to: {output_path}")
        plt.close(fig)

    def generate_report(self, save_dir='./analysis_results'):
        """Generate analysis report"""
        os.makedirs(save_dir, exist_ok=True)

        report_path = os.path.join(save_dir, 'target_analysis_report.txt')

        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write("NEURAL NETWORK TRAINING TARGET DISTRIBUTION ANALYSIS REPORT\n")
            f.write("=" * 80 + "\n\n")

            from datetime import datetime
            f.write(f"Analysis Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Data Directory: {self.feature_dir}\n")

            # Calculate total samples
            total_samples = 0
            for target_name in self.targets:
                if self.target_data[target_name] is not None:
                    total_samples = max(total_samples, len(self.target_data[target_name]))

            f.write(f"Total Samples: {total_samples:,}\n")
            f.write(f"Number of Targets: {len([t for t in self.targets if len(self.target_data[t]) > 0])}\n\n")

            f.write("=" * 80 + "\n")
            f.write("TARGET VARIABLES DESCRIPTION\n")
            f.write("=" * 80 + "\n")
            target_descriptions = {
                'next_days_log_return': 'Future multi-day log return composite score (0-1), higher values indicate higher expected returns',
                'next_1d_buy_timing': 'T+1 day buy timing score (0-1), based on T+1 day lowest price log return',
                'next_1d_rank_score': 'T+1 day stock strength ranking score (0-1), higher values indicate better ranking',
                'sector_strength': 'Average strength of stock across multiple sectors (0-1)',
                'excess_log_return_over_sectors': 'Whether stock log return exceeds highest sector log return (0-1)',
                'market_positive_log_return_ratio_2d': 'Proportion of stocks with positive log return on 2nd trading day (0-1)',
                'max_drawdown': 'Maximum drawdown risk score (0-1), higher values indicate lower risk'
            }

            for target_name in self.targets:
                f.write(f"{target_name}: {target_descriptions.get(target_name, 'Not defined')}\n")

            f.write("\n" + "=" * 80 + "\n")
            f.write("TARGET STATISTICS SUMMARY\n")
            f.write("=" * 80 + "\n\n")

            for target_name in self.targets:
                stats_info = self.stats.get(target_name, {})
                f.write(f"Target: {target_name}\n")
                f.write("-" * 40 + "\n")

                if stats_info and stats_info.get('count', 0) > 0:
                    f.write(f"Sample Count: {stats_info.get('count', 0):,}\n")
                    f.write(f"Mean: {stats_info.get('mean', 0):.6f}\n")
                    f.write(f"Std Dev: {stats_info.get('std', 0):.6f}\n")
                    f.write(f"Min: {stats_info.get('min', 0):.6f}\n")
                    f.write(f"Max: {stats_info.get('max', 0):.6f}\n")
                    f.write(f"Median: {stats_info.get('median', 0):.6f}\n")
                    f.write(f"Q1 (25th percentile): {stats_info.get('q1', 0):.6f}\n")
                    f.write(f"Q3 (75th percentile): {stats_info.get('q3', 0):.6f}\n")
                    f.write(f"IQR: {stats_info.get('iqr', 0):.6f}\n")
                    f.write(f"Skewness: {stats_info.get('skewness', 0):.6f}\n")
                    f.write(f"Kurtosis: {stats_info.get('kurtosis', 0):.6f}\n")

                    # Check if in 0-1 range
                    in_range_pct = stats_info.get('in_range_0_1_pct', 0)
                    f.write(f"Percentage in [0,1] range: {in_range_pct:.2f}%\n")

                    if in_range_pct < 95:
                        f.write("WARNING: Many samples outside [0,1] range\n")

                    # Check if distribution is balanced
                    mean = stats_info.get('mean', 0.5)
                    if mean < 0.4 or mean > 0.6:
                        f.write(f"WARNING: Mean({mean:.3f}) deviates significantly from 0.5, may cause class imbalance\n")

                    f.write("\nPercentile Statistics:\n")
                    for p in [1, 5, 10, 25, 50, 75, 90, 95, 99]:
                        f.write(f"  P{p}: {stats_info.get(f'p{p}', 0):.6f}\n")

                    f.write("\n")
                else:
                    f.write("No data or statistics available\n\n")

            # Generate data quality check
            f.write("\n" + "=" * 80 + "\n")
            f.write("DATA QUALITY CHECK\n")
            f.write("=" * 80 + "\n\n")

            f.write("1. Missing Values Check:\n")
            for target_name in self.targets:
                max_samples = 0
                for t in self.targets:
                    if self.target_data[t] is not None:
                        max_samples = max(max_samples, len(self.target_data[t]))

                actual_samples = len(self.target_data[target_name]) if self.target_data[target_name] is not None else 0
                missing_pct = (1 - actual_samples / max_samples) * 100 if max_samples > 0 else 100
                f.write(f"  {target_name}: {actual_samples:,} samples, Missing Rate: {missing_pct:.2f}%\n")

            f.write("\n2. Outliers Check (based on IQR method):\n")
            for target_name, stats_info in self.stats.items():
                if stats_info and stats_info.get('count', 0) > 0:
                    q1 = stats_info.get('q1', 0)
                    q3 = stats_info.get('q3', 0)
                    iqr = q3 - q1

                    if iqr > 0:  # Avoid division by zero
                        data = self.target_data[target_name]
                        lower_bound = q1 - 1.5 * iqr
                        upper_bound = q3 + 1.5 * iqr

                        outliers = np.sum((data < lower_bound) | (data > upper_bound))
                        outlier_pct = outliers / len(data) * 100 if len(data) > 0 else 0

                        f.write(f"  {target_name}: {outliers:,} outliers ({outlier_pct:.2f}%)\n")
                    else:
                        f.write(f"  {target_name}: IQR is 0, cannot calculate outliers\n")
                else:
                    f.write(f"  {target_name}: No data\n")

            f.write("\n3. Neural Network Training Recommendations:\n")
            for target_name, stats_info in self.stats.items():
                if stats_info and stats_info.get('count', 0) > 0:
                    mean = stats_info.get('mean', 0.5)
                    std = stats_info.get('std', 0.1)
                    skewness = abs(stats_info.get('skewness', 0))

                    suggestions = []

                    if std < 0.05:
                        suggestions.append("Low variance, model may have difficulty learning effective features")

                    if skewness > 1:
                        suggestions.append(f"Skewed distribution (skewness={skewness:.2f}), consider data transformation")

                    if mean < 0.3 or mean > 0.7:
                        suggestions.append(f"Mean({mean:.2f}) deviates from 0.5, consider balanced sampling")

                    if suggestions:
                        f.write(f"  {target_name}:\n")
                        for suggestion in suggestions:
                            f.write(f"    * {suggestion}\n")
                    else:
                        f.write(f"  {target_name}: Good distribution, can be used directly\n")
                else:
                    f.write(f"  {target_name}: No data, cannot provide recommendations\n")

            # Generate normalization recommendations
            f.write("\n4. Data Preprocessing Recommendations:\n")
            for target_name, stats_info in self.stats.items():
                if stats_info and stats_info.get('count', 0) > 0:
                    min_val = stats_info.get('min', 0)
                    max_val = stats_info.get('max', 1)

                    if min_val < 0 or max_val > 1:
                        f.write(f"  {target_name}: Needs normalization to [0,1] range (current range: [{min_val:.3f}, {max_val:.3f}])\n")
                    else:
                        f.write(f"  {target_name}: Already in [0,1] range, can be used directly\n")
                else:
                    f.write(f"  {target_name}: No data\n")

            f.write("\n" + "=" * 80 + "\n")
            f.write("ANALYSIS COMPLETE\n")
            f.write("=" * 80 + "\n")

        logger.info(f"Generated analysis report: {report_path}")
        return report_path

    def run_full_analysis(self, sample_limit=100000, save_dir='./analysis_results'):
        """
        Run complete analysis pipeline

        Args:
            sample_limit: Limit number of samples to load
            save_dir: Results save directory
        """
        logger.info("Starting complete target distribution analysis...")

        # 1. Load data
        self.load_data(sample_limit=sample_limit)

        # 2. Calculate statistics
        stats = self.calculate_statistics()

        # 3. Generate report
        report_path = self.generate_report(save_dir)

        # 4. Plot various charts
        try:
            self.plot_distributions(save_dir)
        except Exception as e:
            logger.error(f"Error plotting distributions: {e}")

        try:
            self.plot_qq_plots(save_dir)
        except Exception as e:
            logger.error(f"Error plotting QQ plots: {e}")

        # Only plot correlation matrix if enough data
        total_samples = 0
        for target_name in self.targets:
            if self.target_data[target_name] is not None:
                total_samples = max(total_samples, len(self.target_data[target_name]))

        if total_samples >= 100:
            try:
                self.plot_correlation_matrix(save_dir)
            except Exception as e:
                logger.error(f"Error plotting correlation matrix: {e}")

            try:
                self.plot_scatter_pairs(save_dir)
            except Exception as e:
                logger.error(f"Error plotting scatter matrix: {e}")

            # Try time series analysis
            try:
                self.plot_time_series_analysis(save_dir)
            except Exception as e:
                logger.warning(f"Time series analysis failed: {e}")

        # 5. Output key statistics
        logger.info("\n" + "=" * 80)
        logger.info("KEY STATISTICS SUMMARY:")
        logger.info("=" * 80)

        for target_name, stats_info in stats.items():
            if stats_info and stats_info.get('count', 0) > 0:
                logger.info(f"\n{target_name}:")
                logger.info(f"  Sample Count: {stats_info.get('count', 0):,}")
                logger.info(f"  Mean: {stats_info.get('mean', 0):.4f} ± {stats_info.get('std', 0):.4f}")
                logger.info(f"  Range: [{stats_info.get('min', 0):.4f}, {stats_info.get('max', 0):.4f}]")
                logger.info(f"  Median: {stats_info.get('median', 0):.4f}")

                in_range_pct = stats_info.get('in_range_0_1_pct', 0)
                if in_range_pct < 95:
                    logger.warning(f"  WARNING: Only {in_range_pct:.1f}% of samples in [0,1] range")
            else:
                logger.info(f"\n{target_name}: No data")

        logger.info("\n" + "=" * 80)
        logger.info(f"Analysis complete! Results saved to: {save_dir}")
        logger.info(f"Detailed report: {report_path}")
        logger.info("=" * 80)

        return stats


def main():
    """Main function"""
    import argparse

    parser = argparse.ArgumentParser(description='Neural Network Training Target Distribution Analysis Tool')
    parser.add_argument('--feature_dir', type=str, required=True,
                        help='Feature file directory path')
    parser.add_argument('--sample_limit', type=int, default=100000,
                        help='Limit number of samples to analyze (default: 100000)')
    parser.add_argument('--output_dir', type=str, default='./analysis_results',
                        help='Output directory (default: ./analysis_results)')
    parser.add_argument('--date_range', type=str, nargs=2,
                        help='Date range, e.g.: 20220101 20221231')

    args = parser.parse_args()

    # Create analyzer
    analyzer = TargetDistributionAnalyzer(args.feature_dir)

    # Run analysis
    analyzer.run_full_analysis(
        sample_limit=args.sample_limit,
        save_dir=args.output_dir
    )


if __name__ == '__main__':
    main()