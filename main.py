import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


class CountryNotFoundError(Exception):
    pass


def read_data():
    df = pd.read_csv('2015.csv')

    columns = ['Country', 'Region', 'Happiness Rank', 'Happiness Score',
               'Standard Error', 'Economy (GDP per Capita)', 'Family',
               'Health (Life Expectancy)', 'Freedom', 'Trust (Government Corruption)',
               'Generosity', 'Dystopia Residual']

    # Keep the columns in the same order as the short names below
    df = df[columns]
    df.columns = ['Country', 'Region', 'Rank', 'Score', 'StdError', 'Economy',
                  'Family', 'Health', 'Freedom', 'Trust', 'Generosity', 'Residual']
    return df


def show_data(df):
    print('\nFirst 5 rows')
    print(df.head())
    print('\nLast 5 rows')
    print(df.tail())
    print('\nRows:', df.shape[0])
    print('Columns:', df.shape[1])
    print('\nData types')
    print(df.dtypes)


def count_missing(df):
    missing = df.isna()
    # Count the gaps in each column, then add the counts together
    per_column = missing.sum()
    total = per_column.sum()
    return total


def replace_outliers(values):
    mean = np.mean(values)
    std = values.std()
    median = np.median(values)

    # Values more than two standard deviations from the mean are outliers
    lower = mean - 2 * std
    upper = mean + 2 * std

    new_values = []
    for value in values:
        if value < lower or value > upper:
            new_values.append(median)
        else:
            new_values.append(value)

    return new_values


def clean_data(df):
    data = df.copy()
    missing = count_missing(df)

    if len(df) == 0:
        raise ValueError('The file has no rows.')

    # Only check for outliers if the whole table has no missing values
    if missing > 0:
        for column in df.columns:
            values = df[column]
            if values.count() == 0:
                raise ValueError(f'No values in {column}')

            if column == 'Country' or column == 'Region':
                # The most frequent text appears first
                counts = values.value_counts()
                mode = counts.index[0]
                data[column] = values.fillna(mode)
            else:
                median = values.median()
                data[column] = values.fillna(median)
    else:
        # The first two columns contain text
        for column in df.columns[2:]:
            data[column] = replace_outliers(df[column])

    return data


def show_cleaning(original, cleaned):
    before = count_missing(original)
    after = count_missing(cleaned)
    print('\nMissing values before cleaning:', before)
    print('Missing values after cleaning:', after)

    if before > 0:
        print('\nMissing values replaced with the median or mode')
        changed = original.isna()
    else:
        print('\nOutliers replaced with the column median')
        changed = original != cleaned

    changes = changed.sum()
    print(changes)
    print('Total replacements:', changes.sum())

    mean_before = original['Score'].mean()
    mean_after = cleaned['Score'].mean()
    print('\nMean score before cleaning:', mean_before)
    print('Mean score after cleaning: ', mean_after)


def statistics(df):
    numbers = df.iloc[:, 2:]
    means = numbers.mean()
    medians = numbers.median()
    deviations = numbers.std()

    table = {'Mean': means, 'Median': medians, 'Std': deviations}
    print('\nCleaned data')
    print(pd.DataFrame(table))


def correlations(df):
    # Rank depends on Score, so we compare only the six factors
    factors = ['Economy', 'Family', 'Health', 'Freedom', 'Trust', 'Generosity']
    columns = ['Score'] + factors
    selected = df[columns]
    matrix = selected.corr()
    results = matrix['Score']

    print('\nCorrelation with happiness score (cleaned data)')
    strongest = factors[0]
    best_r = results[strongest]

    for factor in factors:
        r = results[factor]
        print(f'{factor}: {r}')

        # A strong correlation can also be negative
        if np.abs(r) > np.abs(best_r):
            strongest = factor
            best_r = r

    print(f'\nStrongest relationship: {strongest} (r = {best_r})')
    if best_r > 0:
        print(f'Countries with higher {strongest} values tend to have higher scores.')
    elif best_r < 0:
        print(f'Countries with higher {strongest} values tend to have lower scores.')


def histogram(df):
    plt.figure(figsize=(8, 5))
    plt.hist(df['Score'], 10, color='teal')
    plt.title('Distribution of happiness scores after cleaning')
    plt.xlabel('Happiness score')
    plt.ylabel('Number of countries')
    plt.show()


def boxplot(original, cleaned):
    plt.figure(figsize=(7, 5))
    plt.boxplot([original['Score'], cleaned['Score']])
    plt.title('Happiness scores before and after cleaning')
    plt.xlabel('1 = Original scores          2 = Cleaned scores')
    plt.ylabel('Happiness score')
    plt.show()


def scatter_plot(df):
    plt.figure(figsize=(8, 5))
    plt.scatter(df['Economy'], df['Score'], color='teal', s=22)
    plt.title('Economy and happiness after cleaning')
    plt.xlabel('GDP per capita contribution')
    plt.ylabel('Happiness score')
    plt.show()


def top_countries(df):
    ranked = df.sort_values('Rank')
    top = ranked.head(10)
    table = top.set_index('Rank')
    print(table[['Country', 'Score']])

    # The first horizontal bar is at the bottom
    top = top.sort_values('Score')
    plt.figure(figsize=(8, 5), layout='constrained')
    plt.barh(top['Country'], top['Score'], color='steelblue')
    plt.title('Top 10 countries in the 2015 report')
    plt.xlabel('Happiness score')
    plt.show()


def add_categories(df):
    data = df.copy()
    levels = []
    for score in data['Score']:
        if score >= 7:
            levels.append('High')
        elif score >= 5:
            levels.append('Medium')
        else:
            levels.append('Low')

    data['Level'] = levels
    average = data['Score'].mean()
    # A positive difference means the country scored above average
    data['Difference'] = data['Score'] - average
    return data


def filter_countries(data):
    text = input('Minimum score (0 to 10): ')
    try:
        minimum = float(text)
    except ValueError:
        print('Enter a number, for example 6.5.')
        return

    if not (minimum >= 0 and minimum <= 10):
        print('The score must be between 0 and 10.')
        return

    result = data[data['Score'] >= minimum]
    print('\nCountries found:', len(result))
    for i in result.index:
        country = result.loc[i, 'Country']
        score = result.loc[i, 'Score']
        level = result.loc[i, 'Level']
        print(country, score, level)


def categories(data):
    print('\nLow: below 5, Medium: 5 to below 7, High: 7 or more')
    print(data['Level'].value_counts())


def regions(df):
    names = df['Region'].unique()
    for region in names:
        group = df[df['Region'] == region]
        total = len(group)
        average = group['Score'].mean()
        print(f'{region}: {total} countries, mean score {average}')


def search_country(data):
    name = input('Country name: ')
    # Ignore extra spaces and capital letters in the search
    name = name.strip().lower()

    for country in data['Country']:
        if country.lower() == name:
            result = data[data['Country'] == country]
            print(result.T)
            return

    raise CountryNotFoundError('Country not found. Use its English name.')


def main():
    try:
        original = read_data()
        cleaned = clean_data(original)

        # Use the published scores for country lookups, even for outliers
        if count_missing(original) > 0:
            countries = add_categories(cleaned)
        else:
            countries = add_categories(original)
    except Exception as error:
        print('Could not load 2015.csv:', error)
        return

    while True:
        print('World Happiness Report 2015\n1. Dataset overview\n2. Cleaning results\n3. Statistics\n4. Correlations\n5. Histogram\n6. Boxplot\n7. Economy and happiness\n8. Top 10 countries\n9. Filter by minimum score\n10. Happiness categories\n11. Regional averages\n12. Find a country\n0. Exit')

        choice = input('Choose an option: ').strip()
        match choice:
            case '1':
                show_data(original)
            case '2':
                show_cleaning(original, cleaned)
            case '3':
                statistics(cleaned)
            case '4':
                correlations(cleaned)
            case '5':
                histogram(cleaned)
            case '6':
                boxplot(original, cleaned)
            case '7':
                scatter_plot(cleaned)
            case '8':
                top_countries(countries)
            case '9':
                filter_countries(countries)
            case '10':
                categories(countries)
            case '11':
                regions(countries)
            case '12':
                try:
                    search_country(countries)
                except CountryNotFoundError as error:
                    print(error)
            case '0':
                break
            case _:
                print('Choose a number from 0 to 12.')


if __name__ == '__main__':
    main()
