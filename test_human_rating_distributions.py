import unittest
from xml.etree import ElementTree as ET

from analyze_relations import corr,ranks
from human_rating_distributions import dot_distribution,mean_scatter,raw_ratings


class RatingDistributionTests(unittest.TestCase):
    def test_each_original_rating_is_one_dot_with_unmodified_y(self):
        humans=[dict(experiment='test',pair='A-B',index=1,respondent='1',human=.3),
                dict(experiment='test',pair='A-B',index=2,respondent='1',human=.3)]
        observers=[dict(experiment='test',pair='A-B',index=1,respondent='9001',label='文字版',human=-.2)]
        records=raw_ratings(humans,observers)
        svg=ET.fromstring(dot_distribution(records))
        dots=svg.findall('{http://www.w3.org/2000/svg}circle')
        self.assertEqual(len(dots),3)
        participant=[dot for dot in dots if dot.attrib['data-value']=='0.3']
        self.assertEqual(len(participant),2)
        self.assertEqual(participant[0].attrib['cy'],participant[1].attrib['cy'])
        self.assertNotEqual(participant[0].attrib['cx'],participant[1].attrib['cx'])

    def test_group_means_pair_only_matching_scene_keys(self):
        points=[dict(experiment=experiment,pair='A-B',index=index,group=group,mean=value+offset)
                for experiment,index,value in [('one',1,-.3),('two',1,.2)]
                for group,offset in [('text',0),('video',.2)]]
        points.append(dict(experiment='other',pair='A-B',index=1,group='video',mean=1))
        svg=ET.fromstring(mean_scatter(points,'text','video',corr,ranks))
        dots=svg.findall('{http://www.w3.org/2000/svg}circle')
        self.assertEqual(len(dots),2)
        for dot in dots:
            self.assertAlmostEqual(float(dot.attrib['data-second'])-float(dot.attrib['data-first']),.2)
        self.assertIn('r=+1.000',mean_scatter(points,'text','video',corr,ranks))


if __name__=='__main__':
    unittest.main()
