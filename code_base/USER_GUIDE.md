# 🚗 Bangkok Traffic Safety Monitor - User Guide

## 📖 Recommended Reading Order

To get the most out of this dashboard, follow these steps:

1. **Start with the Overview Section** - Look at the key metrics at the top to understand the overall situation
2. **Check the Alert Banner** - See if there are any high-risk locations that need immediate attention
3. **Review the Safety Overview Charts** - Understand patterns by time, road type, and weather
4. **Explore the Interactive Maps** - See where dangerous areas are located geographically
5. **Use the Sidebar Filters** - Narrow down to specific conditions you're interested in
6. **Check the Rankings Table** - See detailed statistics for each camera location

---

## 🎯 Overview and How to Use

### What This Dashboard Does

The **Bangkok Traffic Safety Monitor** is a real-time accident prediction system that:

- Analyzes CCTV camera footage from across Bangkok
- Predicts which locations are most likely to have accidents in the next hour
- Shows patterns related to time of day, weather conditions, and road types
- Helps identify dangerous areas that need attention

### Key Components

#### 1️⃣ **Top Metrics Panel**
- **📹 Cameras Monitored**: Total number of CCTV cameras being analyzed
- **🖼️ Total Snapshots Analyzed**: Number of images processed with current filters
- **⚠️ Dangerous Situations Detected**: Count of high-risk scenarios identified
- **🎯 Overall Accident Likelihood**: Average probability of accident across all cameras
- **🔴 High-Risk Locations**: Number of cameras classified as high risk

#### 2️⃣ **Alert Banner**
When high-risk locations are detected, a red alert banner appears showing:
- Number of high-risk locations
- The most dangerous area
- The specific accident risk percentage

#### 3️⃣ **Safety Overview Charts**
Five interactive charts showing:
- Distribution of cameras across risk categories
- Spread of accident risk scores
- Accident patterns by time of day (hourly)
- Risk levels by road type
- Impact of rain on accident likelihood

#### 4️⃣ **Interactive Risk Map**
Shows all camera locations color-coded by risk level:
- 🔴 **Red dots** = High risk
- 🟠 **Orange dots** = Medium risk  
- 🟢 **Green dots** = Low risk

Click on any dot to see detailed information about that location.

#### 5️⃣ **Danger Zone Heatmap**
A heat map showing concentrated areas of high accident risk:
- **Dark red areas** = Highest danger zones
- **Orange/yellow areas** = Moderate danger zones
- Transparent areas = Lower risk

#### 6️⃣ **Location Rankings Table**
Complete list of all cameras sorted by risk level, showing:
- Camera ID and location details
- Risk level and accident probability
- Road characteristics (type, lanes, speed limit)
- Number of snapshots analyzed

---

## ⚠️ Risk Level Classification

### How Risk Levels Are Determined

The system calculates an **accident risk score** for each camera based on:
- Historical accident data at that location
- Time of day and weather conditions
- Road characteristics (type, lanes, speed limit)
- Statistical reliability adjustment (more data = more reliable score)

### Risk Categories

#### 🔴 High Risk
- **Definition**: Top 20% of cameras with highest accident probability
- **Default Setting**: Top 20% (configurable from 5% to 50%)
- **What it means**: These locations have significantly higher accident rates than average
- **Action**: Extra caution needed; consider traffic management interventions

#### 🟠 Medium Risk  
- **Definition**: Next 30% of cameras below high risk
- **Default Setting**: Next 30% (configurable from 10% to 60%)
- **What it means**: Above-average accident risk but not in the highest tier
- **Action**: Stay alert; monitor for changing conditions

#### 🟢 Low Risk
- **Definition**: Remaining cameras with lowest accident probability
- **Percentage**: Whatever remains after High and Medium (default: bottom 50%)
- **What it means**: Below-average accident risk compared to other locations
- **Action**: Normal driving caution still required

### Example Calculation

If you have 100 cameras total with default settings:
- **High Risk**: Top 20 cameras (20%)
- **Medium Risk**: Next 30 cameras (30%)
- **Low Risk**: Remaining 50 cameras (50%)

The actual accident risk percentages vary by location, but high-risk cameras typically show 2-10% accident probability in the next hour, while low-risk cameras might show 0.5-2%.

---

## 🗺️ Understanding the Heatmap

### What the Heatmap Shows

The **Danger Zone Map** (heatmap) visualizes concentrated areas where accidents are most likely to occur by:

1. **Taking all selected risk-level cameras** (default: High risk only)
2. **Spreading their risk** across nearby areas based on the "Area spread" setting
3. **Combining overlapping risks** to show cumulative danger zones
4. **Color-coding by intensity**:
   - 🔴 **Dark Red** = Highest concentration of dangerous cameras
   - 🟠 **Orange** = Moderate risk concentration
   - 🟡 **Yellow** = Lower but notable risk
   - 🔵 **Transparent** = Below threshold (not shown)

### Heatmap Settings Explained

#### Area Spread (Bandwidth)
- **Default**: 1.0 km
- **Range**: 0.2 km to 5.0 km
- **What it does**: Controls how far the risk "spreads" from each camera
  - Lower values (0.2-0.5 km) = Sharp, localized hotspots
  - Higher values (3-5 km) = Broad regional risk zones

#### Map Detail Level (Grid Resolution)
- **Default**: 300 cells
- **Range**: 100 to 400 cells
- **What it does**: Controls how fine-grained the map is
  - Lower values (100-150) = Faster loading, blockier appearance
  - Higher values (350-400) = Smoother visualization, slower to load

#### Hide Low-Risk Areas Below
- **Default**: 30% of peak
- **Range**: 5% to 60%
- **What it does**: Only shows areas above this threshold
  - Lower values (5-15%) = More areas visible (including minor risks)
  - Higher values (40-60%) = Only the most dangerous zones shown

#### Color Intensity
- **Default**: 55%
- **Range**: 20% to 100%
- **What it does**: How opaque the danger zones appear
  - Lower values (20-40%) = More transparent, roads visible underneath
  - Higher values (70-100%) = More vivid colors, hides map details

### Interpreting the Heatmap

✅ **Use the heatmap to:**
- Identify geographic clusters of dangerous locations
- See which neighborhoods or corridors have concentrated risk
- Understand regional patterns beyond individual cameras
- Plan traffic management strategies for problem areas

❌ **Don't use the heatmap for:**
- Finding exact camera locations (use the Interactive Risk Map instead)
- Precise accident probabilities (see the Rankings Table for numbers)

---

## 📊 Using the Sidebar Filters

### 🎯 Filter by Risk Level
Choose which risk categories to display across all visualizations

### How Many Cameras Are 'High Risk'?
Adjust what percentage of cameras are classified as high risk (default: top 20%)

### How Many Cameras Are 'Medium Risk'?
Adjust what percentage are medium risk (default: next 30%)

### Data Smoothing
Adjusts for cameras with less data to make predictions more reliable (default: 20)

### 📅 Filter Data
- **Date Range**: Select specific dates to analyze
- **Time of Day**: Filter by hour (0-23) to see morning vs evening patterns
- **Road Types**: Choose specific road categories
- **Rainy Conditions Only**: Show only snapshots taken during rain

### 🗺️ Danger Zone Map Settings
Control how the heatmap is displayed (see Heatmap section above)

### Map Background Style
Choose between Dark, Light, or Road map backgrounds for better visibility

---

## 💡 Tips for Effective Use

### For Traffic Managers
1. Check the dashboard during peak hours (7-9 AM, 5-7 PM)
2. Use the "Recent Dangerous Situations" section to respond to current risks
3. Compare rain vs dry conditions to plan weather-related interventions
4. Export the rankings table for detailed reporting

### For Researchers
1. Use date range filters to analyze long-term trends
2. Compare risk patterns across different road types
3. Study the hourly accident pattern chart for temporal insights
4. Adjust data smoothing to balance reliability vs sensitivity

### For General Public
1. Check high-risk locations before planning your route
2. See which times of day are most dangerous
3. Understand how weather affects accident risk
4. Use the maps to identify areas requiring extra caution

---

## 🔧 Technical Details

### Data Source
- Real CCTV camera footage from Bangkok
- Processed images with accident prediction labels
- Weather data (precipitation)
- Road characteristics (type, lanes, speed limits)

### Statistical Method
- Uses **empirical Bayes smoothing** to adjust for data reliability
- Cameras with more data get more weight in their raw statistics
- Cameras with less data are adjusted toward the overall average
- This prevents single lucky/unlucky events from dominating the rankings

### Heatmap Technology
- Uses **Kernel Density Estimation (KDE)** with Haversine distance metric
- Accounts for Earth's curvature in distance calculations
- Weighted by accident risk scores for more accurate danger zones

---

## ❓ Common Questions

**Q: Why does a camera show low risk despite recent accidents?**  
A: The system considers patterns over time, not individual events. A single accident doesn't necessarily indicate high future risk.

**Q: Why do risk levels change when I adjust the percentage sliders?**  
A: Risk levels are relative rankings. If you change what % counts as "high risk," cameras get reclassified, but their actual accident probability doesn't change.

**Q: What does "smoothed risk" mean?**  
A: It's the statistically adjusted accident probability that accounts for data reliability. More reliable than raw rates.

**Q: Why are some high-risk cameras in unexpected locations?**  
A: The model identifies genuine risk factors you might not expect - check the road type, time of day, and weather conditions for that location.

**Q: How often is the data updated?**  
A: Depends on your data source. The dashboard analyzes whatever data is in the `cctv_interim.csv` file.

---

## 📞 Support

For technical issues or questions about the dashboard:
- Check the data filters - most issues come from restrictive filters showing no results
- Ensure `cctv_interim.csv` is in the correct location
- Try resetting filters to defaults

---

**Version**: 1.0  
**Last Updated**: December 2026
